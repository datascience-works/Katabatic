"""Logging helpers for Katabatic.

The library does not configure logging when imported. Each module gets a
named logger with logging.getLogger(__name__), and the application decides
how messages look by calling setup_logging().
"""

from __future__ import annotations

import logging

DEFAULT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def setup_logging(
    level: int | str = logging.INFO,
    fmt: str = DEFAULT_FORMAT,
) -> None:
    """Send Katabatic's log messages to stderr at the given level.

    Only the "katabatic" logger is configured, so the root logger and other
    libraries are left alone. Calling this more than once does not add
    duplicate handlers.
    """
    logger = logging.getLogger("katabatic")
    logger.setLevel(level)

    if not any(getattr(h, "_katabatic_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(fmt))
        handler._katabatic_handler = True
        logger.addHandler(handler)
