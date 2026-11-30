"""Root package for AIDM 6th Edition Group 4.

Attaches a ``NullHandler`` to the package logger so library imports emit no
``No handler found`` warnings when callers do not configure logging.

Ref: Docs/implementation_plan.md, section 7, WP-00.
"""

from __future__ import annotations

import logging

__version__ = "0.1.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["__version__"]
