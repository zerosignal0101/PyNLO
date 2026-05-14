# -*- coding: utf-8 -*-
"""
Logging utilities for PyNLO.

Usage:
    from pynlo.utility.logger import get_logger

    log = get_logger(__name__)  # Creates logger named after the module
    log.debug("Debug message")
    log.info("Info message")
    log.warning("Warning message")
    log.error("Error message")

Environment variables:
    PYNLO_LOG_LEVEL: Override log level (DEBUG, INFO, WARNING, ERROR)
    PYNLO_LOG_FILE: Enable file logging to specified path
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Optional

# Default log level
DEFAULT_LEVEL = logging.WARN

# Color codes for terminal output
COLOR_RESET = "\033[0m"
COLOR_RED = "\033[91m"
COLOR_YELLOW = "\033[93m"
COLOR_BLUE = "\033[94m"
COLOR_GREEN = "\033[92m"
COLOR_GRAY = "\033[90m"


class ColoredFormatter(logging.Formatter):
    """Colored formatter for console output."""

    COLORS = {
        logging.DEBUG: COLOR_BLUE,
        logging.INFO: COLOR_GREEN,
        logging.WARNING: COLOR_YELLOW,
        logging.ERROR: COLOR_RED,
        logging.CRITICAL: COLOR_RED,
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, COLOR_RESET)
        record.levelname = f"{color}{record.levelname}{COLOR_RESET}"
        record.name = f"{COLOR_GRAY}{record.name}{COLOR_RESET}"
        return super().format(record)


class PyNLOLoggerManager:
    """
    Centralized logger manager for PyNLO.

    Manages logger hierarchy and configuration.
    """

    _instance: Optional["PyNLOLoggerManager"] = None
    _initialized: bool = False

    def __new__(cls) -> "PyNLOLoggerManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        # Get log level from environment or use default
        env_level = os.environ.get("PYNLO_LOG_LEVEL", "").upper()
        if env_level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            self._default_level = getattr(logging, env_level)
        else:
            self._default_level = DEFAULT_LEVEL

        # Create root pynlo logger
        self._root_logger = logging.getLogger("pynlo")
        self._root_logger.setLevel(self._default_level)

        # Clear any existing handlers
        self._root_logger.handlers.clear()

        # Console handler with colors
        self._console_handler = logging.StreamHandler(sys.stdout)
        self._console_handler.setLevel(self._default_level)
        colored_formatter = ColoredFormatter(
            fmt="[%(name)s] %(asctime)s.%(msecs)03d %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        self._console_handler.setFormatter(colored_formatter)
        self._root_logger.addHandler(self._console_handler)

        # File handler if path specified
        self._file_handler: Optional[logging.FileHandler] = None
        self._configure_file_handler()

        # Disable propagation to avoid duplicate messages
        # Child loggers (pynlo.workspace, etc.) will use their own handlers
        self._root_logger.propagate = False

    def _configure_file_handler(self) -> None:
        """Configure file handler if PYNLO_LOG_FILE is set."""
        log_file = os.environ.get("PYNLO_LOG_FILE")
        if log_file:
            # Ensure directory exists
            log_dir = os.path.dirname(log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)

            self._file_handler = logging.FileHandler(
                log_file, mode="a", encoding="utf-8"
            )
            self._file_handler.setLevel(self._default_level)
            file_formatter = logging.Formatter(
                fmt="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            self._file_handler.setFormatter(file_formatter)
            self._root_logger.addHandler(self._file_handler)

    def get_logger(self, name: str = "pynlo") -> logging.Logger:
        """
        Get or create a logger for PyNLO.

        Parameters
        ----------
        name : str
            Logger name. Use __name__ for module-specific loggers.

        Returns
        -------
        logging.Logger
            Configured logger instance.
        """
        return logging.getLogger(name)

    def set_level(self, level: int, logger_name: Optional[str] = None) -> None:
        """
        Set logging level.

        Parameters
        ----------
        level : int
            Logging level (e.g., logging.DEBUG).
        logger_name : str, optional
            If provided, set level for specific logger.
            If None, set level for root pynlo logger.
        """
        if logger_name:
            logger = logging.getLogger(logger_name)
        else:
            logger = self._root_logger
        logger.setLevel(level)

        # Also set handler level
        for handler in logger.handlers:
            handler.setLevel(level)

    def enable_module(self, module_name: str) -> None:
        """
        Enable logging for a specific module.

        Parameters
        ----------
        module_name : str
            Module name to enable (e.g., "pynlo.workspace" or "pynlo")
        """
        logger = logging.getLogger(module_name)
        logger.setLevel(self._default_level)

    def disable_module(self, module_name: str) -> None:
        """
        Disable logging for a specific module.

        Parameters
        ----------
        module_name : str
            Module name to disable
        """
        logger = logging.getLogger(module_name)
        logger.setLevel(logging.CRITICAL + 1)  # Effectively disable


# Module-level convenience functions
_manager: Optional[PyNLOLoggerManager] = None


def _get_manager() -> PyNLOLoggerManager:
    """Get or create the logger manager."""
    global _manager
    if _manager is None:
        _manager = PyNLOLoggerManager()
    return _manager


def get_logger(name: str = "pynlo") -> logging.Logger:
    """
    Get or create a logger for PyNLO.

    Parameters
    ----------
    name : str
        Logger name. Use __name__ for module-specific loggers.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    Examples
    --------
    >>> from pynlo.utility.logger import get_logger
    >>> log = get_logger(__name__)  # Module-specific logger
    >>> log = get_logger("pynlo.workspace")  # Specific subsystem
    """
    return _get_manager().get_logger(name)


def set_level(level: int, logger_name: Optional[str] = None) -> None:
    """
    Set logging level.

    Parameters
    ----------
    level : int
        Logging level (e.g., logging.DEBUG).
    logger_name : str, optional
        If provided, set level for specific logger.
    """
    _get_manager().set_level(level, logger_name)


def enable_module(module_name: str) -> None:
    """Enable logging for a specific module."""
    _get_manager().enable_module(module_name)


def disable_module(module_name: str) -> None:
    """Disable logging for a specific module."""
    _get_manager().disable_module(module_name)