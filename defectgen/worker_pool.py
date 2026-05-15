"""
Background worker pool that decouples the GUI from Gemini latency.

Forked from synthetic_corrosion_generator@v7.worker_pool; renamed to handle
the general DefectJob type (which covers both corrosion and oil-leak defects).
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable

from .gemini_client import GeminiConfig, request_cancel, reset_cancel
from .pipeline import (DefectBatchJob, DefectBatchJobResult, DefectJob,
                        DefectJobResult, PipelinePaths,
                        run_defect_batch_job, run_defect_job)

log = logging.getLogger(__name__)


OnCompleteCb = Callable[[DefectJobResult | DefectBatchJobResult], None]


class WorkerPool:
    """Background executor for DefectJobs (corrosion or oil leak)."""

    def __init__(
        self,
        gemini_cfg: GeminiConfig,
        paths: PipelinePaths,
        prompts_path: Path,
        max_workers: int = 2,
        on_complete: OnCompleteCb | None = None,
    ) -> None:
        self.gemini_cfg = gemini_cfg
        self.paths = paths
        self.prompts_path = prompts_path
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="defectgen")
        self.on_complete = on_complete
        # Clear any stale cancellation from a prior session so this pool starts fresh
        reset_cancel()

        self._pending = 0
        self._done = 0
        self._failed = 0
        self._lock = threading.Lock()

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.paths.logs / f"run_{ts}.jsonl"
        self._log_lock = threading.Lock()

    @property
    def pending(self) -> int:
        with self._lock: return self._pending

    @property
    def done(self) -> int:
        with self._lock: return self._done

    @property
    def failed(self) -> int:
        with self._lock: return self._failed

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(self, job: DefectJob) -> Future:
        with self._lock:
            self._pending += 1
            current = self._pending
        log.info(
            "[queue+] %s seg=%d variant=%s refs=%d seed=%d v=%d  (pending=%d)",
            Path(job.image_path).name, job.segment_index, job.variant.value,
            len(job.reference_image_paths), job.seed, job.variant_idx, current,
        )
        fut = self.executor.submit(self._run_one, job)
        fut.add_done_callback(self._on_future_done)
        return fut

    def submit_batch(self, job: DefectBatchJob) -> Future:
        """Submit a batch that corrodes multiple segments into ONE final image."""
        with self._lock:
            self._pending += 1
            current = self._pending
        log.info(
            "[queue+ batch] %s n_segments=%d variant=%s refs=%d seed=%d v=%d  (pending=%d)",
            Path(job.image_path).name, len(job.bboxes), job.variant.value,
            len(job.reference_image_paths), job.seed, job.variant_idx, current,
        )
        fut = self.executor.submit(self._run_one_batch, job)
        fut.add_done_callback(self._on_future_done)
        return fut

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run_one(self, job: DefectJob) -> DefectJobResult:
        started = datetime.now()
        try:
            result = run_defect_job(job, self.gemini_cfg, self.paths, self.prompts_path)
            self._log({
                "ts": started.isoformat(),
                "status": "ok",
                "duration_s": result.duration_s,
                "stem": Path(result.label_path).stem,
                "final": result.final_path,
            })
            return result
        except Exception as e:  # noqa: BLE001
            log.error(
                "[FAIL] %s seg=%d variant=%s seed=%d v=%d -> %s: %s",
                Path(job.image_path).name, job.segment_index, job.variant.value,
                job.seed, job.variant_idx, type(e).__name__, str(e)[:200],
            )
            self._log({
                "ts": started.isoformat(),
                "status": "fail",
                "error": f"{type(e).__name__}: {e}",
                "image": job.image_path,
                "segment_index": job.segment_index,
                "variant": job.variant.value,
                "seed": job.seed,
                "variant_idx": job.variant_idx,
            })
            raise

    def _run_one_batch(self, job: DefectBatchJob) -> DefectBatchJobResult:
        started = datetime.now()
        try:
            result = run_defect_batch_job(
                job, self.gemini_cfg, self.paths, self.prompts_path,
            )
            self._log({
                "ts": started.isoformat(),
                "status": "ok",
                "type": "batch",
                "duration_s": result.duration_s,
                "n_segments": len(job.bboxes),
                "stem": Path(result.label_path).stem,
                "final": result.final_path,
            })
            return result
        except Exception as e:  # noqa: BLE001
            log.error(
                "[FAIL batch] %s n_segments=%d variant=%s seed=%d -> %s: %s",
                Path(job.image_path).name, len(job.bboxes), job.variant.value,
                job.seed, type(e).__name__, str(e)[:200],
            )
            self._log({
                "ts": started.isoformat(),
                "status": "fail",
                "type": "batch",
                "error": f"{type(e).__name__}: {e}",
                "image": job.image_path,
                "n_segments": len(job.bboxes),
                "segment_indices": list(job.segment_indices),
                "variant": job.variant.value,
                "seed": job.seed,
            })
            raise

    def _on_future_done(self, fut: Future) -> None:
        with self._lock:
            self._pending -= 1
            if fut.exception() is None:
                self._done += 1
            else:
                self._failed += 1
            log.info("[counts] pending=%d done=%d failed=%d", self._pending, self._done, self._failed)
        if self.on_complete is not None and fut.exception() is None:
            try:
                self.on_complete(fut.result())
            except Exception:  # noqa: BLE001
                pass

    def _log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._log_lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def shutdown(self, wait: bool = True, cancel_inflight: bool = True) -> None:
        """Shut down the pool.

        If cancel_inflight=True (default), trip the gemini_client cancel flag so
        any worker stuck in a retry sleep / rate-limiter wait bails out within
        ~200ms instead of finishing its full retry budget. Workers mid-HTTP
        will still take up to the request timeout to return.
        """
        if cancel_inflight:
            log.info("worker_pool: requesting cancellation of in-flight Gemini calls")
            request_cancel()
        self.executor.shutdown(wait=wait)
