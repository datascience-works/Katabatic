"""Tests for katabatic.logging_config.setup_logging."""

from __future__ import annotations

import logging

import pytest

from katabatic.logging_config import DEFAULT_FORMAT, setup_logging


def _our_handlers(logger):
    """Return only the handler(s) setup_logging() itself added."""
    return [h for h in logger.handlers if getattr(h, "_katabatic_handler", False)]


@pytest.fixture(autouse=True)
def _reset_katabatic_logger():
    """Ensure setup_logging() in one test never leaks into another.

    The "katabatic" logger is a module-level singleton, so without this,
    handlers added by one test would still be attached during later tests
    in the same pytest session.
    """
    logger = logging.getLogger("katabatic")
    original_handlers = list(logger.handlers)
    original_level = logger.level
    yield
    logger.handlers = original_handlers
    logger.setLevel(original_level)


def test_setup_logging_adds_exactly_one_handler():
    logger = logging.getLogger("katabatic")
    setup_logging()
    ours = _our_handlers(logger)
    assert len(ours) == 1
    assert isinstance(ours[0], logging.StreamHandler)


def test_setup_logging_is_idempotent():
    """Calling setup_logging() more than once must not add duplicate handlers."""
    logger = logging.getLogger("katabatic")
    setup_logging()
    setup_logging()
    setup_logging()
    assert len(_our_handlers(logger)) == 1


def test_setup_logging_sets_level():
    logger = logging.getLogger("katabatic")
    setup_logging(level=logging.DEBUG)
    assert logger.level == logging.DEBUG


def test_setup_logging_accepts_level_as_string():
    logger = logging.getLogger("katabatic")
    setup_logging(level="WARNING")
    assert logger.level == logging.WARNING


def test_setup_logging_uses_default_format_by_default():
    logger = logging.getLogger("katabatic")
    setup_logging()
    handler = _our_handlers(logger)[0]
    assert handler.formatter._fmt == DEFAULT_FORMAT


def test_setup_logging_accepts_custom_format():
    custom_fmt = "%(levelname)s: %(message)s"
    logger = logging.getLogger("katabatic")
    setup_logging(fmt=custom_fmt)
    handler = _our_handlers(logger)[0]
    assert handler.formatter._fmt == custom_fmt


def test_only_katabatic_logger_is_configured():
    """setup_logging() must not touch the root logger or other libraries."""
    root_handlers_before = list(logging.getLogger().handlers)
    setup_logging()
    assert list(logging.getLogger().handlers) == root_handlers_before


def test_log_message_is_emitted_through_configured_handler(capsys):
    setup_logging(level=logging.INFO)
    logger = logging.getLogger("katabatic.test_module")
    logger.info("hello from a submodule")

    captured = capsys.readouterr()
    assert "hello from a submodule" in captured.err
    assert "katabatic.test_module" in captured.err
    assert "INFO" in captured.err
