import warnings
from importlib.metadata import version, PackageNotFoundError

from .base import TasData
from .tas.taipan import Taipan
from .tas.sika import Sika
from .tas.bt7 import BT7
from .tas.bt4 import BT4

# The GUI is optional. Only a genuinely missing Qt stack should be tolerated:
# any other ImportError (or a Qt plugin/DLL load failure raised as ImportError)
# is a real problem and must not be silently reported as "QtPy not found".
try:
    from .gui.TASDataBrowser import main
except ImportError as exc:
    missing = getattr(exc, "name", None) or ""
    root = missing.split(".")[0]
    if root in {"qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6"}:
        warnings.warn('QtPy not found, cannot run Resolution GUI')
    else:
        raise

try:
    __version__ = version("tasvisan")   # matches name in pyproject.toml
except PackageNotFoundError:
    __version__ = "unknown"


__all__ = ['TasData', 'Taipan', 'Sika', 'BT7', 'BT4']