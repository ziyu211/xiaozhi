"""pip wrapper: scrub proxy env vars (duplicate-case keys break the env block),
then run pip install from official PyPI, logging to a file."""
import os
import sys

LOG = open(os.path.join(os.path.dirname(__file__), "pip_install.log"),
           "w", encoding="utf-8")


def log(msg):
    LOG.write(msg + "\n")
    LOG.flush()


for k in list(os.environ):
    if k.lower() in ("https_proxy", "http_proxy", "no_proxy"):
        try:
            del os.environ[k]
        except KeyError:
            pass

log("proxies after scrub: %s" % [k for k in os.environ
                                 if "proxy" in k.lower()])
sys.argv = ["pip", "install",
            "numpy", "pymupdf", "rapidocr-onnxruntime", "onnxruntime",
            "opencv-python", "pillow",
            "--index-url", "https://pypi.org/simple",
            "--disable-pip-version-check"]

from pip._internal.cli.main import main  # noqa: E402

try:
    rc = main()
except SystemExit as e:
    rc = e.code
except Exception as e:
    log("EXC: %r" % (e,))
    rc = 99
log("pip rc=%s" % rc)
LOG.close()
sys.exit(rc or 0)
