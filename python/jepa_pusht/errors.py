"""Stable failures at the Python and process boundaries (specification 04)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import NoReturn, TypedDict

CLEANUP_WARNING: ContextVar[Callable[[str], None] | None] = ContextVar(
    "cleanup_warning", default=None
)

MESSAGES = {
    "E_USAGE": "Invalid command or arguments. See --help.",
    "E_CONFIG": "Invalid configuration or unsafe output path.",
    "E_DEPENDENCY": "Required runtime unavailable. Check make setup and make native.",
    "E_FETCH": "Research input transfer failed.",
    "E_INTEGRITY": "Input identity mismatch. Verify the pinned source or regenerate its parent.",
    "E_SCHEMA": "Unsupported or malformed record.",
    "E_DATA": "Invalid data layout, split or row sequence.",
    "E_CHECKPOINT": "Checkpoint does not match the trusted training state.",
    "E_NUMERIC": "Invalid numeric state. The operation has been stopped.",
    "E_FORMAT": "Invalid .jepa v2 graph.",
    "E_LIMIT": "Resource limit exceeded.",
    "E_INPUT": "Invalid array, state, seed or solver argument.",
    "E_CLOSED": "The handle is closed. Open a new instance.",
    "E_BUSY": "Output is reserved. Check the owner before recovering a stale lock.",
    "E_IO": "Local file operation failed. Check permissions and available space.",
    "E_EVAL": "Incomplete or incompatible task outcomes.",
    "E_PARITY": "The runtime disagrees with a reference case.",
    "E_GATE": "Release evidence is missing, invalid or below threshold.",
    "E_WORKER": "A worker failed. Restart from the last verified receipt.",
    "E_CANCELLED": "Operation interrupted.",
    "E_INTERNAL": "Unexpected internal failure.",
}


class Failure(TypedDict):
    schema: int
    kind: str
    code: str
    stage: str
    field: str | None
    message: str
    retryable: bool
    run_id: str | None


class StageError(Exception):
    """Keep arbitrary exception text in __cause__, never in diagnostics."""

    def __init__(self, code: str, field: str | None = None, *, transient: bool = False):
        self.code = code
        self.field = field if field and re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", field) else None
        self.retryable = code == "E_FETCH" and transient
        super().__init__(f"{code} {MESSAGES[code]}" + (f" ({self.field})" if self.field else ""))

    def record(self, stage: str, run_id: str | None = None) -> Failure:
        return Failure(
            schema=1,
            kind="error",
            code=self.code,
            stage=stage,
            field=self.field,
            message=MESSAGES[self.code],
            retryable=self.retryable,
            run_id=run_id,
        )

    @property
    def status(self) -> int:
        return {"E_USAGE": 2, "E_CANCELLED": 130}.get(self.code, 1)


class Invalid(StageError, ValueError):
    """A validation contract was violated."""


class FileFailure(StageError, OSError):
    """A local or remote input could not be transferred."""


class ExecutionError(StageError, RuntimeError):
    """A stage could not complete."""


def fail(code: str, field: str | None = None) -> NoReturn:
    if code in {"E_FETCH", "E_IO"}:
        raise FileFailure(code, field)
    if code in {
        "E_USAGE",
        "E_CONFIG",
        "E_SCHEMA",
        "E_INTEGRITY",
        "E_DATA",
        "E_FORMAT",
        "E_INPUT",
        "E_CHECKPOINT",
    }:
        raise Invalid(code, field)
    raise ExecutionError(code, field)


def classify(error: BaseException) -> StageError:
    if isinstance(error, StageError):
        return error
    if isinstance(error, KeyboardInterrupt):
        return ExecutionError("E_CANCELLED")
    if isinstance(error, ImportError):
        return ExecutionError("E_DEPENDENCY")
    if isinstance(error, OSError):
        return FileFailure("E_IO")
    if isinstance(error, MemoryError):
        return ExecutionError("E_LIMIT")
    return ExecutionError("E_INTERNAL")


@contextmanager
def on_exit(release: Callable[[], object]) -> Iterator[None]:
    """Keep the original fault if returning a resource fails during unwinding."""
    try:
        yield
    except BaseException as primary:
        try:
            release()
        except Exception as secondary:
            code = classify(secondary).code
            primary.add_note(f"Cleanup also failed ({code})")
            warn = CLEANUP_WARNING.get()
            if warn is not None:
                with suppress(Exception):
                    warn(code)
        raise
    else:
        release()
