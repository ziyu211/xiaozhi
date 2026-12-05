"""Entry point: python app.py"""
import sys
from pathlib import Path

# The sherpa-onnx runtime is vendored so local ASR / TTS works without a
# system-wide install and never needs network access at runtime.
_VENDOR = Path(__file__).resolve().parent / "vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from kb.server import main  # noqa: E402

if __name__ == "__main__":
    main()
