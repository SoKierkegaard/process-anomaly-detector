"""
telemetry/telemetry_worker.py — Phase 1

Spawns a single daemon thread that:
  1. Samples every process via psutil on a random 2-5 s interval.
  2. Applies a delta filter — only records a row when a metric changes ≥ 3 %
     compared with the last recorded snapshot for that PID, OR when the
     force-flush timeout elapses (prevents stale-process blindness).
  3. Appends accepted rows to data/process_data.csv in batches.

This module has NO imports from models/ or dashboard/ — isolation is deliberate.
The rest of the app reads process_data.csv; it never calls into this module
beyond start() / stop() / get_latest().
"""

import os
import time
import threading
import random
import logging

import psutil
import pandas as pd
from collections import deque
import numpy as np

from config import (
    SAMPLING_INTERVAL_MIN,
    SAMPLING_INTERVAL_MAX,
    DELTA_THRESHOLD,
    FLUSH_TIMEOUT,
    DATA_PATH,
    DATA_DIR,
)

logger = logging.getLogger(__name__)

# Columns emitted by this worker (raw telemetry — no engineered features yet).
RAW_COLUMNS = [
    "timestamp",
    "pid",
    "name",
    "ram_mb",
    "cpu_percent",
    "threads",
    "age",
]

# Numeric columns used for delta comparison.
DELTA_COLUMNS = ["ram_mb", "cpu_percent", "threads"]


class TelemetryWorker:
    """
    Background telemetry collector.

    Usage
    -----
    >>> worker = TelemetryWorker()
    >>> worker.start()
    ...
    >>> df = worker.get_latest(n=200)
    >>> worker.stop()
    """

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # In-memory row buffer — flushed to CSV periodically.
        self._buffer: list[dict] = []
        self._buffer_lock = threading.Lock()

        # Last recorded metrics per PID — drives delta filtering.
        self._last_snapshot: dict[int, dict] = {}

        # Timestamp of the most recent flush to disk.
        self._last_flush_time: float = time.time()
        
        # Keep recent history in memory for fast UI reads
        self._history = deque(maxlen=5000)
        self._load_history_from_disk()

        self.save_to_csv: bool = False

        os.makedirs(DATA_DIR, exist_ok=True)
        
    def _load_history_from_disk(self):
        if os.path.exists(DATA_PATH):
            try:
                df = pd.read_csv(DATA_PATH)
                self._history.extend(df.tail(5000).to_dict("records"))
            except Exception as e:
                logger.error("Failed to load history: %s", e)

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background sampling thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("TelemetryWorker is already running.")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="telemetry-worker", daemon=True
        )
        self._thread.start()
        logger.info("TelemetryWorker started.")

    def stop(self) -> None:
        """Signal the thread to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        # Flush any remaining buffered rows before exiting.
        self._flush_buffer()
        logger.info("TelemetryWorker stopped.")

    def get_latest(self, n: int = 200) -> pd.DataFrame:
        """
        Return the last *n* rows from the in-memory history.
        Safe to call from the Streamlit main thread at any time.
        """
        if not self._history:
            return pd.DataFrame(columns=RAW_COLUMNS)
        
        # Slicing a deque is not supported, so convert to list first
        recent = list(self._history)[-n:]
        return pd.DataFrame(recent).reset_index(drop=True)

    # ── Internal loop ─────────────────────────────────────────────────────────

    def _run(self) -> None:
        """Main sampling loop — runs on the daemon thread."""
        # First sample call seeds cpu_percent (psutil requires two calls).
        self._warm_up()

        while not self._stop_event.is_set():
            interval = random.uniform(SAMPLING_INTERVAL_MIN, SAMPLING_INTERVAL_MAX)
            self._stop_event.wait(interval)  # interruptible sleep
            if self._stop_event.is_set():
                break

            now = time.time()
            rows = self._sample_processes(now)
            time_since_flush = now - self._last_flush_time
            force_flush = time_since_flush >= FLUSH_TIMEOUT

            accepted: list[dict] = []
            for row in rows:
                pid = row["pid"]
                if force_flush or self._exceeds_delta(pid, row):
                    accepted.append(row)
                    self._last_snapshot[pid] = row  # update snapshot

            if accepted:
                with self._buffer_lock:
                    self._buffer.extend(accepted)
                    self._history.extend(accepted)

            # Flush if we have new rows OR the timeout forced a cycle.
            if accepted or force_flush:
                self._flush_buffer()
                self._last_flush_time = time.time()

    def _warm_up(self) -> None:
        """
        psutil.cpu_percent() returns 0.0 on the very first call per process.
        Calling it once here seeds the internal counter so subsequent reads
        are accurate from the first real sample.
        """
        try:
            for proc in psutil.process_iter(["cpu_percent"]):
                try:
                    proc.cpu_percent()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except Exception:
            pass
        time.sleep(0.5)  # brief pause so the kernel can measure actual CPU

    def _sample_processes(self, now: float) -> list[dict]:
        """
        Iterate over all running processes and return a list of raw metric dicts.
        Processes that disappear mid-iteration or are access-denied are skipped.
        """
        rows: list[dict] = []
        attrs = [
            "pid",
            "name",
            "memory_info",
            "cpu_percent",
            "num_threads",
            "create_time",
        ]

        for proc in psutil.process_iter(attrs):
            try:
                info = proc.info
                if info["memory_info"] is None:
                    continue

                rows.append(
                    {
                        "timestamp": round(now, 3),
                        "pid": info["pid"],
                        "name": info["name"] or "unknown",
                        "ram_mb": round(info["memory_info"].rss / 1_048_576, 3),
                        "cpu_percent": round(info["cpu_percent"] or 0.0, 3),
                        "threads": info["num_threads"] or 1,
                        "age": round(now - (info["create_time"] or now), 2),
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            except Exception as exc:
                logger.debug("Skipped PID %s: %s", getattr(proc, "pid", "?"), exc)

        return rows

    # ── Delta filtering ───────────────────────────────────────────────────────

    def _exceeds_delta(self, pid: int, new_row: dict) -> bool:
        """
        Return True if any DELTA_COLUMN changed by more than DELTA_THRESHOLD
        relative to the last recorded snapshot for this PID.

        New PIDs (no prior snapshot) always pass — they are never filtered out.
        """
        if pid not in self._last_snapshot:
            return True

        old = self._last_snapshot[pid]
        for col in DELTA_COLUMNS:
            old_val = old.get(col, 0.0)
            new_val = new_row.get(col, 0.0)

            if old_val == 0.0:
                # Treat any non-zero new value as an infinite relative change.
                if new_val != 0.0:
                    return True
                continue

            relative_change = abs(new_val - old_val) / abs(old_val)
            if relative_change >= DELTA_THRESHOLD:
                return True

        return False

    # ── CSV flushing ──────────────────────────────────────────────────────────

    def _flush_buffer(self) -> None:
        """
        Write the in-memory buffer to process_data.csv and clear it.
        Thread-safe: acquires the buffer lock before reading/clearing.
        """
        with self._buffer_lock:
            if not self._buffer:
                return
            df = pd.DataFrame(self._buffer, columns=RAW_COLUMNS)
            self._buffer.clear()

        if not self.save_to_csv:
            return

        try:
            write_header = not os.path.exists(DATA_PATH)
            df.to_csv(
                DATA_PATH,
                mode="a",
                header=write_header,
                index=False,
            )
            logger.debug("Flushed %d rows to %s", len(df), DATA_PATH)
        except OSError as exc:
            logger.error("Failed to flush telemetry: %s", exc)
