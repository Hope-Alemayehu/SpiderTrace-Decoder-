"""
Benchmark SpiderTrace-Decoder against MWPM (PyMatching) at multiple
physical error rates, for code distances d=3 and d=5.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymatching
import stim
import torch
from sklearn.metrics import precision_score, recall_score

from data.generate import load_dataset
from decoder.train import load_model


def logical_error_rate_spiderdecoder(
    model, d: int, p: float, data_dir: str = "data/datasets/", n_samples: int = 10000
) -> tuple:
    """
    Load pre-generated dataset for (d, p), run model, threshold at 0.5.
    Returns (ler, precision, recall).
    """
    path = os.path.join(data_dir, f"d{d}_p{p:.4f}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}. Run data/generate.py first.")
    X, y = load_dataset(path)
    if n_samples < len(X):
        X, y = X[:n_samples], y[:n_samples]
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32)
        preds = (torch.sigmoid(model(x_tensor)) >= 0.5).float().numpy()
    true_labels = y.astype(int)
    predicted_labels = preds.astype(int)
    ler = float(np.mean(predicted_labels != true_labels))
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    print(f"  d={d}, p={p}: LER={ler:.4f}, precision={precision:.3f}, recall={recall:.3f}")
    return ler, precision, recall


def logical_error_rate_mwpm(d: int, p: float, n_samples: int = 10000) -> float:
    """
    Use Stim's native detector sampling + PyMatching.
    Returns logical error rate.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
    )
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    sampler = circuit.compile_detector_sampler()
    shots, obs = sampler.sample(n_samples, separate_observables=True)
    predictions = matching.decode_batch(shots)
    return float(np.mean(predictions != obs))


def run_benchmark(
    distances: list = None,
    error_rates: list = None,
    n_samples: int = 10000,
    weight_dir: str = "decoder/weights/",
    data_dir: str = "data/datasets/",
    output_dir: str = "results/",
) -> dict:
    """
    Run full benchmark.
    Returns nested dict: results[d][p] = {"spiderdecoder": float, "mwpm": float}
    Saves results to results/benchmark.json.
    """
    if distances is None:
        distances = [3, 5]
    if error_rates is None:
        error_rates = [0.001, 0.005, 0.01, 0.03, 0.05, 0.1]

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for d in distances:
        n_qubits = 2 * d * d - 1
        weight_path = os.path.join(weight_dir, f"decoder_d{d}.pt")
        if not os.path.exists(weight_path):
            print(f"No model weights found at {weight_path}, skipping d={d}")
            continue

        model = load_model(weight_path, n_qubits=n_qubits)
        results[d] = {}

        for p in error_rates:
            print(f"Benchmarking d={d}, p={p} ...")

            sd_rate, precision, recall = logical_error_rate_spiderdecoder(model, d, p, data_dir, n_samples)
            mwpm_rate = logical_error_rate_mwpm(d, p, n_samples)
            print(f"  MWPM: {mwpm_rate:.4f}")

            results[d][p] = {
                "spiderdecoder": sd_rate,
                "mwpm": mwpm_rate,
                "precision": precision,
                "recall": recall,
            }

    json_path = os.path.join(output_dir, "benchmark.json")
    serialisable = {str(d): {str(p): v for p, v in ps.items()} for d, ps in results.items()}
    with open(json_path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"\nBenchmark results saved to {json_path}")

    return results


PLOT_FLOOR = 1e-5  # LER values below this are "effectively zero" for log-scale plotting


def _apply_floor(vals):
    return [max(v, PLOT_FLOOR) for v in vals]


def _decorate_ax(ax, title):
    ax.axhline(PLOT_FLOOR, color="grey", ls=":", lw=1,
               label="plot floor (LER < 1e-5)")
    ax.set_xlabel("Physical error rate")
    ax.set_ylabel("Logical error rate")
    ax.set_title(f"{title}\nSpiderDecoder operates in noiseless syndrome regime (see README)")
    ax.set_ylim(5e-6, 1.0)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls="--", alpha=0.4)


def plot_threshold(results: dict, save_dir: str = "results/"):
    """
    Plot logical error rate vs physical error rate for each distance.
    LER=0 values are floored to PLOT_FLOOR so they appear on log-scale axes.
    """
    os.makedirs(save_dir, exist_ok=True)

    all_fig, all_ax = plt.subplots(figsize=(7, 5))

    colours = {3: "steelblue", 5: "darkorange"}

    for d, ps in results.items():
        p_vals = sorted(ps.keys())
        sd_vals = _apply_floor([ps[p]["spiderdecoder"] for p in p_vals])
        mwpm_vals = _apply_floor([ps[p]["mwpm"] for p in p_vals])

        # Per-distance plot
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.loglog(p_vals, mwpm_vals, "o-", color="steelblue", label="MWPM")
        ax.loglog(p_vals, sd_vals, "s--", color="darkorange", label="SpiderTrace-Decoder")
        _decorate_ax(ax, f"Surface Code Decoding: SpiderTrace-Decoder vs MWPM (d={d})")
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"threshold_d{d}.png"), dpi=150)
        plt.close(fig)
        print(f"Saved threshold_d{d}.png")

        # Add to combined plot
        colour = colours.get(d, "gray")
        all_ax.loglog(p_vals, mwpm_vals, "o-", color=colour, label=f"MWPM d={d}")
        all_ax.loglog(p_vals, sd_vals, "s--", color=colour, label=f"SpiderDecoder d={d}")

    all_ax.axhline(PLOT_FLOOR, color="grey", ls=":", lw=1,
                   label="plot floor (LER < 1e-5)")
    all_ax.set_xlabel("Physical error rate")
    all_ax.set_ylabel("Logical error rate")
    all_ax.set_title(
        "Surface Code Decoding: SpiderTrace-Decoder vs MWPM\n"
        "SpiderDecoder operates in noiseless syndrome regime (see README)"
    )
    all_ax.set_ylim(5e-6, 1.0)
    all_ax.legend(fontsize=8)
    all_ax.grid(True, which="both", ls="--", alpha=0.4)
    all_fig.tight_layout()
    all_fig.savefig(os.path.join(save_dir, "threshold_combined.png"), dpi=150)
    plt.close(all_fig)
    print("Saved threshold_combined.png")


def _main():
    parser = argparse.ArgumentParser(description="Benchmark SpiderTrace-Decoder vs MWPM")
    parser.add_argument("--distances", nargs="+", type=int, default=[3, 5])
    parser.add_argument(
        "--error_rates", nargs="+", type=float, default=[0.001, 0.005, 0.01, 0.03, 0.05, 0.1]
    )
    parser.add_argument("--n_samples", type=int, default=10000)
    parser.add_argument("--weight_dir", type=str, default="decoder/weights/")
    parser.add_argument("--data_dir", type=str, default="data/datasets/")
    parser.add_argument("--output_dir", type=str, default="results/")
    args = parser.parse_args()

    results = run_benchmark(
        distances=args.distances,
        error_rates=args.error_rates,
        n_samples=args.n_samples,
        weight_dir=args.weight_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
    plot_threshold(results, save_dir=args.output_dir)


if __name__ == "__main__":
    _main()
