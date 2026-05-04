"""
Structured logging setup using structlog.

Configures structlog with:
  - JSON output in production (machine-parseable)
  - Coloured/pretty output in development (human-readable)
  - ISO-8601 timestamps
  - Log level filtering
  - Exception formatting (traceback in ``exception`` key)
  - Automatic request-id propagation via contextvars

Usage:
    from app.core.logging import get_logger

    logger = get_logger(__name__)
    logger.info("retrieval.complete", chunks=len(results), latency_ms=45.8)
    logger.error("llm.timeout", error=str(exc), query_id=query_id)

The ``setup_logging`` function is called once at application startup from
``app/main.py``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, Processor


# ---------------------------------------------------------------------------
# Custom processors
# ---------------------------------------------------------------------------


def _add_log_level(logger: Any, method: str, event_dict: EventDict) -> EventDict:
    """Inject the log level as a string field."""
    event_dict["level"] = method.upper()
    return event_dict


def _drop_color_message_key(logger: Any, method: str, event_dict: EventDict) -> EventDict:
    """Remove the Uvicorn ``color_message`` key that clutters JSON logs."""
    event_dict.pop("color_message", None)
    return event_dict


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def setup_logging(log_level: str = "INFO", json_logs: bool = True) -> None:
    """Configure structlog and the stdlib ``logging`` root logger.

    Call this exactly once at application startup.

    Args:
        log_level: Minimum log level to emit (DEBUG, INFO, WARNING, ERROR).
        json_logs: If True, emit JSON; if False, emit human-friendly output
                   (used in development / local runs).
    """
    log_level_int = getattr(logging, log_level.upper(), logging.INFO)

    # Shared processors used in both JSON and pretty mode
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        _add_log_level,
        _drop_color_message_key,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]

    if json_logs:
        # Production: emit newline-delimited JSON
        renderer: Processor = structlog.processors.JSONRenderer()
    else:
        # Development: emit coloured console output
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            # Prepare exception info for the final renderer
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level_int),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Also configure the stdlib root logger so third-party libraries
    # (SQLAlchemy, httpx, etc.) route through structlog.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level_int,
    )
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error", "fastapi"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger bound to ``name``.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A ``BoundLogger`` that can be used with keyword arguments:
        ``logger.info("event.name", key=value, ...)``
    """
    return structlog.get_logger(name)
