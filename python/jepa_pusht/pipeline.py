"""Stage logging and publication. Only the dispatcher emits protocol data."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TextIO

from jepa_pusht.errors import CLEANUP_WARNING, fail
from jepa_pusht.provenance import (
    Host,
    Manifest,
    Ref,
    byte_ref,
    encode,
    manifest,
    read_json,
    resolve_output,
    utc_now,
    validate_manifest,
    write_bytes,
    write_json,
)

_CURRENT: ContextVar[Stage | None] = ContextVar("current_run", default=None)


def send(stream: TextIO, record: object) -> None:
    stream.write(
        json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    stream.flush()


@contextmanager
def protocol_streams() -> Iterator[tuple[TextIO, TextIO]]:
    """Silence third-party progress, including native writes and child processes."""
    sys.stdout.flush()
    sys.stderr.flush()
    with (
        os.fdopen(os.dup(1), "w", encoding="utf-8") as out,
        os.fdopen(os.dup(2), "w", encoding="utf-8") as err,
        open(os.devnull, "w") as null,
    ):
        try:
            os.dup2(null.fileno(), 1)
            os.dup2(null.fileno(), 2)
            yield out, err
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(out.fileno(), 1)
            os.dup2(err.fileno(), 2)


def progress(unit: str, index: int, count: int, description: str = "") -> None:
    stage = _CURRENT.get()
    # Demo preflight checks the scientific gate before a run identity exists.
    if stage is not None and stage.run_id is not None:
        stage.emit("progress", description, unit=unit, index=index, count=count)


class Stage:
    def __init__(self, root: Path, work: Path, name: str, stream: TextIO):
        self.root = root
        self.work = work
        self.name = name
        self.start = time.monotonic()
        self.seq = 0
        self.stream = stream
        self.run: Manifest | None = None
        self.settings: dict[str, Any] = {}
        self.readonly = False
        self.outputs: list[Ref] = []

    @property
    def run_id(self) -> str | None:
        return self.run["run_id"] if self.run else None

    def begin(
        self, values: dict[str, Any], inputs: list[Ref], host: Host, *, readonly: bool = False
    ) -> Manifest:
        self.settings = {"schema": 1, "kind": "settings", "stage": self.name, "values": values}
        raw = encode(self.settings)
        settings = byte_ref(
            raw, "work/settings/" + byte_ref(raw, "settings.json")["sha256"] + ".json"
        )
        self.run = manifest(self.name, settings, inputs, host, root=self.root)
        self.readonly = readonly
        if not readonly:
            previous = self.path / "manifest.json"
            if previous.exists():
                existing = validate_manifest(read_json(previous))
                if existing["run_id"] != self.run_id:
                    fail("E_BUSY", "run")
                self.run["created"] = existing["created"]
            write_bytes(resolve_output(self.work, settings["path"][5:]), raw, replace=False)
            write_json(self.path / "settings.json", self.settings, replace=False)
        self.emit("start")
        return self.run

    @property
    def path(self) -> Path:
        if not self.run_id:
            fail("E_INTERNAL", "stage")
        return resolve_output(self.work, f"stages/{self.name}/{self.run_id}")

    def emit(
        self,
        event: str,
        message: str = "",
        *,
        unit: str | None = None,
        index: int | None = None,
        count: int | None = None,
        code: str | None = None,
    ) -> None:
        # Only static, caller-selected status text and aggregate counts belong here.
        safe = message.encode(errors="replace")[:512].decode(errors="ignore")
        if re.search(r"[^\w .,+-]|\b(?:bearer|password|token|authorization)\b", safe, re.I):
            safe = "detail omitted"
        send(
            self.stream,
            {
                "schema": 1,
                "kind": "event",
                "run_id": self.run_id,
                "stage": self.name,
                "seq": self.seq,
                "at": utc_now(),
                "elapsed_ms": self.elapsed,
                "event": event,
                "unit": unit,
                "index": index,
                "count": count,
                "code": code,
                "message": safe,
            },
        )
        self.seq += 1

    @property
    def elapsed(self) -> float:
        return (time.monotonic() - self.start) * 1000

    def commit(self, outputs: list[Ref]) -> Manifest:
        """Bind immutable parents before making a stage's public commit marker visible."""
        if not self.run:
            fail("E_INTERNAL", "stage")
        self.run["outputs"] = sorted(outputs, key=lambda r: r["path"])
        return validate_manifest(self.run)

    def publish_settings(self) -> Ref:
        return write_json(
            resolve_output(self.root, f"results/runs/{self.run_id}/settings.json"),
            self.settings,
            name=f"results/runs/{self.run_id}/settings.json",
            replace=False,
        )

    def publish_receipt(self) -> None:
        if not self.run or self.run["dirty"] or self.readonly:
            fail("E_INTEGRITY", "producer")
        self.publish_settings()
        write_json(
            resolve_output(self.root, f"results/runs/{self.run_id}/manifest.json"),
            self.run,
            replace=False,
        )

    def finish(self, outputs: list[Ref]) -> dict[str, Any]:
        if not self.run:
            fail("E_INTERNAL", "stage")
        if not self.readonly:
            if not self.run["outputs"]:
                self.commit(outputs)
            marker = self.path / "manifest.json"
            if marker.exists():
                existing = validate_manifest(read_json(marker))
                if existing["run_id"] != self.run_id or existing["outputs"] != self.run["outputs"]:
                    fail("E_BUSY", "run")
            else:
                write_json(marker, self.run, replace=False)
        self.emit("finish")
        return {
            "schema": 1,
            "kind": "complete",
            "stage": self.name,
            "run_id": self.run_id,
            "outputs": outputs,
            "elapsed_ms": self.elapsed,
        }

    @contextmanager
    def active(self) -> Iterator[None]:
        token = _CURRENT.set(self)
        warnings = CLEANUP_WARNING.set(self._cleanup_warning)
        try:
            yield
        finally:
            CLEANUP_WARNING.reset(warnings)
            _CURRENT.reset(token)

    def _cleanup_warning(self, code: str) -> None:
        if self.run_id is not None:
            self.emit("warning", "cleanup failed", code=code)
