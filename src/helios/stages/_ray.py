"""Ray parallel execution, centralized worker status reporting, and failure aggregation.

Execution is serial and single-process by default: :class:`ParallelConfig` only
enables Ray when attaching to an existing cluster (``ray_address``) or when more
than one CPU is requested (``max_cpus > 1``).

- Without ``ray_address``, a local Ray runtime is started respecting
  ``CUDA_VISIBLE_DEVICES`` and ``max_cpus``, and shut down on exit.
- With ``ray_address``, the existing cluster is attached and left running on
  exit so bash scripts or services can share the pool across sequential or
  concurrent commands.

Workers never touch the coordinator's ``status.json`` / ``events.jsonl``: they
write their own ``workers/<worker-id>.log`` and forward log / lifecycle events
to a status actor that the coordinator drains while it renders one console
progress display. The actor mailbox is bounded (``STATUS_MAILBOX_LIMIT``): when
a chatty worker outruns the coordinator, the oldest ``log``/progress events are
dropped and counted (``dropped_events`` in ``status.json``); lifecycle events
are never dropped. Ray task results are authoritative for completion.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from helios.progress import DEFAULT_PROGRESS, Progress, ProgressReporter, worker_log

T = TypeVar("T")

WorkStatus = Literal["queued", "running", "completed", "skipped", "failed"]


@dataclass(frozen=True)
class ParallelConfig:
    """Runtime parallelism passed from the CLI (``--ray-address``, ``--max-cpus``)."""

    ray_address: str | None = None
    max_cpus: int | None = None

    @property
    def enabled(self) -> bool:
        """Whether work units run on Ray instead of inline in this process."""
        return self.ray_address is not None or (self.max_cpus or 0) > 1


@dataclass(frozen=True)
class WorkContext:
    """What a work unit receives besides its item: a progress sink, its worker identity, and the run's logs."""

    progress: Progress
    worker_id: str
    log_path: Path | None = None
    run_dir: Path | None = None

    @property
    def log_path_str(self) -> str | None:
        return str(self.log_path) if self.log_path is not None else None

    @property
    def run_id(self) -> str | None:
        """The run's ID (its logs directory name), or ``None`` when logs are not saved."""
        return self.run_dir.name if self.run_dir is not None else None


@dataclass(frozen=True)
class WorkResult:
    """Outcome of one work unit, returned (never raised) by workers."""

    work_id: str
    worker_id: str
    status: WorkStatus
    log_path: str | None = None
    error: str | None = None
    traceback_text: str | None = None


@dataclass(frozen=True)
class WorkFailure:
    """Record of one failed work unit."""

    work_id: str
    worker_id: str
    error: str
    traceback_text: str
    log_path: str | None = None

    @classmethod
    def from_result(cls, result: WorkResult) -> WorkFailure:
        return cls(
            work_id=result.work_id,
            worker_id=result.worker_id,
            error=result.error or "Task failed",
            traceback_text=result.traceback_text or "",
            log_path=result.log_path,
        )


class StageExecutionError(RuntimeError):
    """Raised at the end of a stage when one or more work units failed."""

    def __init__(self, stage: str, failures: Sequence[WorkFailure]) -> None:
        self.stage = stage
        self.failures = tuple(failures)
        summary = "; ".join(f"{f.work_id}: {f.error}" for f in self.failures[:5])
        super().__init__(f"{stage} had {len(self.failures)} failed work unit(s): {summary}")


@dataclass
class RunStatusTracker:
    """Coordinator-owned per-unit state machine (queued -> running -> terminal).

    Counts are derived from unit states, so late or duplicate worker events can
    never leave the summary inconsistent with the authoritative task results.
    """

    stage: str
    work_ids: Sequence[str]
    states: dict[str, WorkStatus] = field(init=False)
    active_workers: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.states = {wid: "queued" for wid in self.work_ids}

    def on_start(self, work_id: str, worker_id: str, log_path: str | None, ts: float | None = None) -> None:
        if self.states.get(work_id) not in {"queued", "running"}:
            return
        if self.states.get(work_id) == "queued":
            self.states[work_id] = "running"
        self.active_workers[worker_id] = {
            "work_id": work_id,
            "detail": "running",
            "log_path": log_path,
            "ts": ts or time.time(),
        }

    def on_progress(self, worker_id: str, detail: str, ts: float | None = None) -> None:
        if worker_id in self.active_workers:
            self.active_workers[worker_id].update(detail=detail, ts=ts or time.time())

    def on_result(self, result: WorkResult) -> None:
        self.states[result.work_id] = result.status
        active = self.active_workers.get(result.worker_id)
        if active is not None and active["work_id"] == result.work_id:
            del self.active_workers[result.worker_id]

    def snapshot(self) -> dict[str, Any]:
        counts = {status: 0 for status in ("queued", "running", "completed", "skipped", "failed")}
        for status in self.states.values():
            counts[status] += 1
        return {
            "stage": self.stage,
            "counts": {"total": len(self.states), **counts},
            "active_workers": dict(self.active_workers),
        }


def available_cpu_count(max_cpus: int | None = None) -> int:
    """Available CPU budget respecting OS affinity, SLURM, and optional cap."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_JOB_CPUS_PER_NODE")
    if slurm_cpus:
        try:
            cpus = min(cpus, int(slurm_cpus.split("(")[0]))
        except ValueError:
            pass
    if max_cpus is not None and max_cpus > 0:
        cpus = min(cpus, int(max_cpus))
    return max(1, cpus)


def available_gpu_count() -> int:
    """Available GPU count respecting CUDA_VISIBLE_DEVICES and torch.cuda."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        vis = vis.strip()
        if not vis or vis in {"-1", "none", "NoDevFiles"}:
            return 0
        return len([x for x in vis.split(",") if x.strip()])
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


@contextmanager
def ray_session(config: ParallelConfig | None = None) -> Iterator[bool]:
    """Manage a Ray connection: start/stop local Ray or attach without stopping."""
    cfg = config or ParallelConfig()
    if not cfg.enabled:
        yield False
        return

    import ray

    started_locally = False
    if not ray.is_initialized():
        if cfg.ray_address:
            ray.init(address=cfg.ray_address, ignore_reinit_error=True, log_to_driver=False)
        else:
            ray.init(
                num_cpus=available_cpu_count(cfg.max_cpus),
                num_gpus=available_gpu_count(),
                include_dashboard=False,
                ignore_reinit_error=True,
                log_to_driver=False,
            )
            started_locally = True
    try:
        yield True
    finally:
        if started_locally and ray.is_initialized():
            ray.shutdown()


def _level(name: object) -> int:
    level = logging.getLevelName(str(name or "INFO"))
    return level if isinstance(level, int) else logging.INFO


def worker_identity(prefix: str = "worker") -> str:
    host = socket.gethostname().split(".")[0]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_tag = f"-gpu{vis}" if vis else ""
    return f"{prefix}-{host}-{os.getpid()}{gpu_tag}"


#: Maximum buffered worker events between coordinator drains.
STATUS_MAILBOX_LIMIT = 10_000
#: Event kinds that must never be dropped under backpressure.
_LIFECYCLE_EVENTS = frozenset({"start"})


class _StatusActor:
    """Bounded event mailbox: workers push, the coordinator drains (wrapped by ``ray.remote`` lazily)."""

    def __init__(self, limit: int = STATUS_MAILBOX_LIMIT) -> None:
        self.limit = limit
        self.events: list[dict[str, Any]] = []
        self.dropped = 0

    def push(self, event: dict[str, Any]) -> None:
        if len(self.events) >= self.limit and event.get("kind") not in _LIFECYCLE_EVENTS:
            for i, old in enumerate(self.events):
                if old.get("kind") not in _LIFECYCLE_EVENTS:
                    del self.events[i]
                    self.dropped += 1
                    break
        self.events.append(event)

    def drain(self) -> tuple[list[dict[str, Any]], int]:
        out, self.events = self.events, []
        dropped, self.dropped = self.dropped, 0
        return out, dropped


class _ActorSink:
    """A :class:`~helios.progress.EventSink` forwarding worker events to the status actor."""

    def __init__(self, handle: Any, worker_id: str, work_id: str) -> None:
        self.handle = handle
        self.worker_id = worker_id
        self.work_id = work_id

    def event(self, kind: str, **fields: Any) -> None:
        self.handle.push.remote(
            {"kind": kind, "worker_id": self.worker_id, "work_id": self.work_id, "ts": time.time(), **fields}
        )


class _WorkActor:
    """Keep model caches alive while processing one unit at a time."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn

    def execute(self, *args: Any) -> WorkResult:
        return _execute_unit(self.fn, *args)


def gpu_reservation(device: str, parallel: ParallelConfig | None) -> float | None:
    """None requests automatic cluster GPU detection, not driver-only detection."""
    if not device.startswith("cuda"):
        return 0.0
    if parallel is not None and parallel.enabled:
        return None
    return 1.0 if available_gpu_count() else 0.0


def _execute_unit(
    fn: Callable[[T, WorkContext], str | None],
    item: T,
    work_id: str,
    stage: str,
    logs_dir: str | None,
    actor_handle: Any,
    num_cpus: float,
) -> WorkResult:
    """Ray task body: run one unit with a worker-local Progress and return a WorkResult."""
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, int(num_cpus))))
    worker_id = worker_identity("ray")
    with worker_log(logs_dir, worker_id) as (logger, log_path):
        sink = _ActorSink(actor_handle, worker_id, work_id)
        ctx = WorkContext(
            Progress(reporter=sink, use_tqdm=False, logger=logger), worker_id, log_path,
            Path(logs_dir) if logs_dir is not None else None,
        )
        sink.event("start", log_path=ctx.log_path_str)
        logger.info(f"START stage={stage} work_id={work_id} host={socket.gethostname()} pid={os.getpid()}")
        try:
            status = fn(item, ctx) or "completed"
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error(f"FAILED stage={stage} work_id={work_id}\n{tb}")
            return WorkResult(work_id, worker_id, "failed", ctx.log_path_str, f"{type(exc).__name__}: {exc}", tb)
        logger.info(f"DONE stage={stage} work_id={work_id} status={status}")
        return WorkResult(work_id, worker_id, status, ctx.log_path_str)  # type: ignore[arg-type]


def run_work_units(
    units: Sequence[T],
    fn: Callable[[T, WorkContext], str | None],
    *,
    stage: str,
    unit_id: Callable[[T], str] = str,
    progress: Progress = DEFAULT_PROGRESS,
    parallel: ParallelConfig | None = None,
    num_cpus: float = 1.0,
    num_gpus: float | None = 0.0,
    continue_on_error: bool = True,
    persistent_workers: bool = False,
) -> list[WorkStatus]:
    """Execute ``units`` inline or across Ray tasks with centralized status & error reporting.

    ``fn(unit, ctx)`` returns ``"skipped"`` when the unit was skipped, or
    ``"completed"`` (or ``None``) when computed; ``ctx.progress`` is the sink the
    unit should log through. Unit ids must be unique within one call. Failed
    units are collected and raised together as :class:`StageExecutionError`
    after the remaining units finish (unless ``continue_on_error`` is false).
    ``persistent_workers`` uses a bounded actor pool with one active unit per
    actor and process-local model caches. Actors live for this call only.
    ``num_gpus=None`` reserves one GPU per worker if the cluster has GPUs.
    """
    cfg = parallel or ParallelConfig()
    if num_cpus <= 0 or (num_gpus is not None and num_gpus < 0):
        raise ValueError("Worker CPU reservations must be positive and GPU reservations nonnegative.")
    work_ids = [unit_id(u) for u in units]
    if len(set(work_ids)) != len(work_ids):
        raise ValueError(f"{stage}: work unit IDs must be unique.")
    tracker = RunStatusTracker(stage, work_ids)
    reporter = progress.reporter if isinstance(progress.reporter, ProgressReporter) else None
    run_logs_dir = reporter.out_dir if reporter is not None else None
    failures: list[WorkFailure] = []
    results: list[WorkStatus] = ["queued"] * len(units)

    def publish(status: str | None = None) -> None:
        if reporter is None:
            return
        if status is None:
            reporter.update(**tracker.snapshot())
        else:
            reporter.stage(stage, status, **tracker.snapshot())

    def record(idx: int, result: WorkResult) -> None:
        tracker.on_result(result)
        results[idx] = result.status
        if result.status == "failed":
            failures.append(WorkFailure.from_result(result))
            progress.log(
                f"FAILED {stage} work_id={result.work_id} worker={result.worker_id} "
                f"log={result.log_path}: {result.error}",
                level=logging.ERROR,
            )
        publish()

    def finish() -> list[WorkStatus]:
        publish("failed" if failures else "completed")
        if failures:
            raise StageExecutionError(stage, failures)
        return results

    publish("running")

    if not cfg.enabled or not units:
        worker_id = worker_identity("local")
        with worker_log(run_logs_dir, worker_id) as (logger, log_path):
            ctx = WorkContext(progress, worker_id, log_path, run_logs_dir)
            for idx, (item, wid) in enumerate(zip(progress.task(units, desc=stage), work_ids, strict=True)):
                tracker.on_start(wid, worker_id, ctx.log_path_str)
                publish()
                logger.info(f"START stage={stage} work_id={wid}")
                try:
                    status = fn(item, ctx) or "completed"
                except Exception as exc:
                    tb = traceback.format_exc()
                    logger.error(f"FAILED stage={stage} work_id={wid}\n{tb}")
                    record(
                        idx, WorkResult(wid, worker_id, "failed", ctx.log_path_str, f"{type(exc).__name__}: {exc}", tb)
                    )
                    if not continue_on_error:
                        publish("failed")
                        raise
                    continue
                logger.info(f"DONE stage={stage} work_id={wid} status={status}")
                record(idx, WorkResult(wid, worker_id, status, ctx.log_path_str))  # type: ignore[arg-type]
        return finish()

    with ray_session(cfg):
        import ray

        actor: Any = ray.remote(_StatusActor).options(num_cpus=0).remote()
        resources = ray.cluster_resources()
        if num_gpus is None:
            num_gpus = 1.0 if resources.get("GPU", 0) >= 1 else 0.0
        cpu_budget = resources.get("CPU", 0)
        if cfg.max_cpus is not None:
            cpu_budget = min(cpu_budget, cfg.max_cpus)
        if cpu_budget < num_cpus or resources.get("GPU", 0) < num_gpus:
            ray.kill(actor)
            raise ValueError(f"Cluster cannot satisfy per-worker resources: CPU={num_cpus}, GPU={num_gpus}.")
        count = min(len(units), int(cpu_budget // num_cpus))
        if num_gpus:
            count = min(count, int(resources["GPU"] // num_gpus))
        workers: list[Any] = []
        pending: list[Any] = []
        try:
            if persistent_workers:
                remote_actor = ray.remote(_WorkActor).options(
                    num_cpus=num_cpus,
                    num_gpus=num_gpus,
                    max_restarts=0,
                    max_task_retries=0,
                )
                workers = [remote_actor.remote(fn) for _ in range(count)]
            else:
                remote: Any = ray.remote(num_cpus=num_cpus, num_gpus=num_gpus, max_retries=0)(_execute_unit)

            def submit(slot: int, *args: Any) -> Any:
                if persistent_workers:
                    return workers[slot].execute.remote(*args)
                return remote.remote(fn, *args)

            def replace_dead_worker(slot: int) -> None:
                """A worker that died (e.g. CUDA OOM) must not keep receiving this slot's units."""
                if not persistent_workers:
                    return
                ray.kill(workers[slot], no_restart=True)
                workers[slot] = remote_actor.remote(fn)

            logs_dir_str = str(run_logs_dir) if run_logs_dir is not None else None
            queue = iter(enumerate(zip(units, work_ids, strict=True)))
            refs: dict[Any, tuple[int, str, int]] = {}

            def enqueue(slot: int) -> Any | None:
                next_unit = next(queue, None)
                if next_unit is None:
                    return None
                idx, (item, wid) = next_unit
                ref = submit(slot, item, wid, stage, logs_dir_str, actor, num_cpus)
                refs[ref] = (idx, wid, slot)
                return ref

            dropped_total = 0

            def drain() -> None:
                nonlocal dropped_total
                events, dropped = ray.get(actor.drain.remote())
                if dropped:
                    dropped_total += dropped
                    progress.log(
                        f"{stage}: status mailbox full; dropped {dropped} worker log/progress events "
                        f"({dropped_total} total). Lifecycle events and results are unaffected.",
                        level=logging.WARNING,
                    )
                    if reporter is not None:
                        reporter.update(dropped_events=dropped_total)
                for ev in events:
                    kind = ev.get("kind")
                    worker_id = str(ev.get("worker_id", ""))
                    if kind == "start":
                        tracker.on_start(str(ev.get("work_id", "")), worker_id, ev.get("log_path"), ev.get("ts"))
                    elif kind == "log":
                        progress.log(f"[{ev.get('work_id')}] {ev.get('message', '')}", level=_level(ev.get("level")))
                    else:
                        if kind == "task_start":
                            tracker.on_progress(worker_id, str(ev.get("desc", "running")), ev.get("ts"))
                        if reporter is not None:
                            reporter.event(kind, **{k: v for k, v in ev.items() if k not in {"kind", "ts"}})
                publish()

            pending = [enqueue(slot) for slot in range(count)]
            for _ in progress.task(range(len(units)), desc=stage):
                done: list[Any] = []
                while not done:
                    done, pending = ray.wait(pending, num_returns=1, timeout=0.5)
                    drain()
                idx, wid, slot = refs.pop(done[0])
                try:
                    result = ray.get(done[0])
                except Exception as exc:
                    # The task body returns failures; reaching here means the worker process itself died.
                    first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                    result = WorkResult(wid, "ray-worker", "failed", None, f"{type(exc).__name__}: {first}", str(exc))
                    replace_dead_worker(slot)
                record(idx, result)
                if result.status == "failed" and not continue_on_error:
                    return finish()
                ref = enqueue(slot)
                if ref is not None:
                    pending.append(ref)
            drain()
            return finish()
        finally:
            for ref in pending:
                if not persistent_workers:
                    ray.cancel(ref, force=True)
            for worker in workers:
                ray.kill(worker)
            ray.kill(actor)


def run_cellvit_isolated(
    wsi_path: str,
    *,
    device: str = "cuda",
    image_mpp: float | None = None,
    image_magnification: int | None = None,
    available_cpus: int | None = None,
    available_memory_mb: int | None = None,
    worker_log_path: str | Path | None = None,
    include_background: bool = False,
) -> Any:
    """Run ``segment_cells`` in-process, or in an isolated child process when inside a Ray worker.

    CellViT starts its own internal Ray runtime; inside a Ray worker that would
    collide with the outer cluster, so the segmentation runs in a subprocess
    with the outer ``RAY_*`` environment stripped and its output appended to
    ``worker_log_path``.
    """
    import ray

    from helios.components.cells import segment_cells

    kwargs: dict[str, Any] = {
        "device": device,
        "image_mpp": image_mpp,
        "image_magnification": image_magnification,
        "available_cpus": available_cpus,
        "available_memory_mb": available_memory_mb,
    }
    if include_background:
        kwargs["include_background"] = True
    if not ray.is_initialized():
        return segment_cells(wsi_path, **kwargs)

    import pickle
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        out_pkl = Path(tmp.name)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAY_")}
    code = (
        "import pickle; from helios.components.cells import segment_cells; "
        f"df = segment_cells({wsi_path!r}, **{kwargs!r}); "
        f"pickle.dump(df, open({str(out_pkl)!r}, 'wb'))"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        if worker_log_path is not None:
            with Path(worker_log_path).open("a") as logf:
                logf.write(proc.stdout)
                logf.write(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated CellViT process failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
        with out_pkl.open("rb") as f:
            return pickle.load(f)
    finally:
        out_pkl.unlink(missing_ok=True)
