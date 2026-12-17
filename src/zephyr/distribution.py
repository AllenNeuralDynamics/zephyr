"""The installed distribution: its name on PyPI and its version.

The distribution is ``zephyr-breathing`` (PyPI's ``zephyr`` is another project); the
import package and the command stay ``zephyr``.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

NAME = "zephyr-breathing"


def version() -> str:
    """The installed version, or ``"unknown"`` when zephyr is not installed."""
    try:
        return _version(NAME)
    except PackageNotFoundError:
        return "unknown"
