"""Unified progress + logging for components and stages.

``Progress`` is the single object threaded through the pipeline for user-facing
feedback. It wraps a tqdm progress bar and message logging, and can optionally
forward events to a :class:`ProgressReporter` (status.json + events.jsonl) so a
host/web-app sees the same activity.

Design (see CONTRIBUTING): components take ``progress: Progress = DEFAULT_PROGRESS``
as their *only* framework-ish argument. ``DEFAULT_PROGRESS`` is a shared no-op,
so a component called standalone (a test, a notebook) is silent by default. A
**stage** constructs a real, reporter-backed ``Progress`` and passes it down, so
the decision to show bars / write status files lives in the orchestration layer,
never hidden inside the pure component.
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from time import monotonic
from typing import Any, Protocol, TypeVar

T = TypeVar("T")

_LOG = logging.getLogger("helios")


class EventSink(Protocol):
    """Where a :class:`Progress` forwards its events.

    :class:`~helios.progress.reporter.ProgressReporter` is the coordinator's sink
    (``status.json`` + ``events.jsonl``); parallel workers use a sink that relays
    events to the coordinator instead of touching those files directly.
    """

    def event(self, kind: str, **fields: Any) -> None: ...


class Progress:
    """A progress bar + message sink, optionally backed by a reporter.

    Parameters
    ----------
    reporter:
        Optional :class:`EventSink`; when set, ``log`` and task lifecycle events
        are also forwarded to it (e.g. appended to ``events.jsonl``).
    use_tqdm:
        Render a tqdm bar for :meth:`task`. Disable for non-interactive runs.
    logger:
        Logger for :meth:`log`. Defaults to the ``helios`` logger.
    enabled:
        When ``False`` the instance is a no-op (this is ``DEFAULT_PROGRESS``).
    """

    def __init__(
        self,
        *,
        reporter: EventSink | None = None,
        use_tqdm: bool = True,
        logger: logging.Logger | None = None,
        enabled: bool = True,
    ) -> None:
        self.reporter = reporter
        self.use_tqdm = use_tqdm
        self.logger = logger or _LOG
        self.enabled = enabled

    # -- constructors ---------------------------------------------------------

    @classmethod
    def console(cls, *, reporter: EventSink | None = None) -> Progress:
        """A visible, console-backed progress (tqdm bar + logging)."""
        return cls(reporter=reporter, use_tqdm=True, enabled=True)

    @classmethod
    def null(cls) -> Progress:
        """A no-op progress: no bar, no logging, no reporter."""
        return cls(use_tqdm=False, enabled=False)

    # -- messages -------------------------------------------------------------

    def log(self, message: str, *, level: int = logging.INFO) -> None:
        if not self.enabled:
            return
        self.logger.log(level, message)
        if self.reporter is not None:
            self.reporter.event("log", level=logging.getLevelName(level), message=message)

    # -- iteration / bars -----------------------------------------------------

    def task(self, iterable: Iterable[T], *, total: int | None = None, desc: str = "") -> Iterator[T]:
        """Iterate ``iterable`` while showing a bar and emitting start/done events."""
        if not self.enabled:
            yield from iterable
            return

        if total is None:
            total = _safe_len(iterable)
        if self.reporter is not None:
            self.reporter.event("task_start", desc=desc, total=total)

        n = 0
        for item in self._wrap(iterable, total=total, desc=desc):
            yield item
            n += 1

        if self.reporter is not None:
            self.reporter.event("task_done", desc=desc, count=n)

    def timed(self, items: Sequence[T], desc: str, *, unit: str = "slides", interval: float = 30.0) -> Iterator[T]:
        """Iterate ``items``, logging count, rate, elapsed time and ETA every ``interval`` seconds and at the end."""
        total = len(items)
        if not self.enabled or total == 0:
            yield from items
            return
        self.log(f"{desc} 0/{total} {unit}")
        started = last_log = monotonic()
        for count, item in enumerate(items, 1):
            yield item
            now = monotonic()
            if now - last_log >= interval or count == total:
                elapsed = now - started
                self.log(
                    f"{desc} {count}/{total} {unit} rate={count / max(elapsed, 1e-9):.2f}/s "
                    f"elapsed={duration(elapsed)} ETA={duration(elapsed / count * (total - count))}"
                )
                last_log = now

    @contextmanager
    def step(self, desc: str) -> Iterator[None]:
        """Log the start of a single long call, then its elapsed time."""
        self.log(f"{desc} started")
        started = monotonic()
        yield
        self.log(f"{desc} done elapsed={duration(monotonic() - started)}")

    def subtask(self, desc: str) -> Progress:
        """A child progress sharing the same reporter (for nested work)."""
        if not self.enabled:
            return self
        child = Progress(reporter=self.reporter, use_tqdm=self.use_tqdm, logger=self.logger)
        child.log(desc)
        return child

    # -- internals ------------------------------------------------------------

    def _wrap(self, iterable: Iterable[T], *, total: int | None, desc: str) -> Iterable[T]:
        if not self.use_tqdm:
            return iterable
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return iterable
        return tqdm(iterable, total=total, desc=desc, disable=not sys.stderr.isatty())


def duration(seconds: float | None) -> str:
    """``HH:MM:SS``, or ``"estimating"`` when unknown."""
    if seconds is None:
        return "estimating"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _safe_len(iterable: Iterable[object]) -> int | None:
    try:
        return len(iterable)  # type: ignore[arg-type]
    except TypeError:
        return None


#: Shared no-op progress used as the default for pure components.
DEFAULT_PROGRESS = Progress.null()
