"""Domain errors. The API layer maps each class to one HTTP status code."""

from __future__ import annotations


class LiniaError(Exception):
    """Base class; the message is safe to show to the user."""


class NotFound(LiniaError):
    """A document, page, line, snapshot or job does not exist (404)."""


class Conflict(LiniaError):
    """The operation clashes with the current state, e.g. an old revision (409)."""


class Invalid(LiniaError):
    """The input is well-formed but not acceptable (422)."""


class QueueFull(LiniaError):
    """Too many processing jobs are waiting (429)."""
