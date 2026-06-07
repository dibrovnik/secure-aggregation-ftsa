"""
metrics.py - MetricRecorder for measuring time, communication, memory, and energy
of secure aggregation protocol phases.
"""
import time
import pickle
import tracemalloc
import csv
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any


def sizeof_msg(obj) -> int:
    """Return the serialized byte size of obj using pickle."""
    return len(pickle.dumps(obj))


@dataclass
class MetricRecord:
    run_id: int
    protocol: str
    n: int
    m: int
    p: float
    t: int
    g: Optional[int]
    role: str
    phase: str
    T: float = 0.0           # seconds
    V_in: int = 0            # bytes received
    V_out: int = 0           # bytes sent
    Mem: float = 0.0         # MB peak
    E: float = 0.0           # Joules
    correct: Optional[bool] = None
    recovery_failed: bool = False


class MetricRecorder:
    """
    Records per-phase resource metrics for protocol runs.

    Parameters
    ----------
    P_cpu : float
        CPU power in watts (default 15 W)
    e_tx : float
        Energy per byte transmitted in J/byte (default 1e-7)
    """

    def __init__(self, P_cpu: float = 15.0, e_tx: float = 1e-7):
        self.P_cpu = P_cpu
        self.e_tx = e_tx
        self._records: List[MetricRecord] = []
        self._current: Optional[MetricRecord] = None
        self._t_start: float = 0.0
        self._mem_start: int = 0

    @contextmanager
    def measure(self, run_id: int, protocol: str, n: int, m: int,
                p: float, t: int, g: Optional[int], role: str, phase: str):
        """
        Context manager that records timing and memory for a protocol phase.
        Usage::

            with recorder.measure(run_id, 'ftsa_fixed', n, m, p, t, g, 'client', 'encrypt') as rec:
                rec.V_in = sizeof_msg(received_msg)
                result = do_work(...)
                rec.V_out = sizeof_msg(result)
        """
        rec = MetricRecord(
            run_id=run_id, protocol=protocol, n=n, m=m,
            p=p, t=t, g=g, role=role, phase=phase
        )
        self._current = rec

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            yield rec
        finally:
            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            rec.T = elapsed
            rec.Mem = peak / (1024 * 1024)  # bytes -> MB
            # Energy: computation + communication
            rec.E = rec.T * self.P_cpu + (rec.V_in + rec.V_out) * self.e_tx
            self._records.append(rec)
            self._current = None

    def add_record(self, rec: MetricRecord):
        """Manually add a completed MetricRecord."""
        self._records.append(rec)

    def records(self) -> List[MetricRecord]:
        return list(self._records)

    def to_csv(self, path: str):
        """Export all records to a flat CSV file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        if not self._records:
            return
        fieldnames = list(asdict(self._records[0]).keys())
        write_header = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for r in self._records:
                writer.writerow(asdict(r))
        self._records.clear()

    def clear(self):
        self._records.clear()
