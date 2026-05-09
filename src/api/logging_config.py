"""
Structured logging configuration for the API.

Uses structlog for JSON logging in production (LOG_FORMAT=json)
and colored console output in development (default).
"""

import os
import sys
import structlog
from structlog.stdlib import LoggerFactory


def configure_logging():
    """
    Configure structlog based on LOG_FORMAT environment variable.
    
    - LOG_FORMAT=json: Production - JSON output for log aggregation
    - Any other value (default): Development - colored console output
    """
    log_format = os.environ.get('LOG_FORMAT', 'console')
    
    if log_format == 'json':
        # Production: JSON renderer
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.JSONRenderer()
            ],
            wrapper_class=structlog.stdlib.BoundLogger,
            context_class=dict,
            logger_factory=LoggerFactory(),
            cache_logger_on_first_use=True,
        )
    else:
        # Development: colored console output
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.dev.ConsoleRenderer()
            ],
            wrapper_class=structlog.stdlib.BoundLogger,
            context_class=dict,
            logger_factory=LoggerFactory(),
            cache_logger_on_first_use=True,
        )


def get_logger(name: str = None):
    """
    Get a structlog logger instance.
    
    Args:
        name: Logger name (optional)
        
    Returns:
        Configured structlog logger
    """
    return structlog.get_logger(name)


# Configure on module import
configure_logging()