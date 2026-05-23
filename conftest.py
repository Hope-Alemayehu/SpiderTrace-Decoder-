import os
import sys

# On Windows, PyTorch DLLs need to be on the search path before import.
# This is a known issue with PyTorch 2.x on some Windows configurations.
if sys.platform == "win32":
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
            if os.path.isdir(torch_lib):
                os.add_dll_directory(torch_lib)
    except Exception:
        pass
