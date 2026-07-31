"""Collecte de metriques et logging."""

import json
import time
from pathlib import Path
from typing import Optional

from core.types import MetricEntry, TaskResult


class MetricsCollector:
    def __init__(self, log_dir: Optional[str] = None):
        self._log_dir = Path(log_dir) if log_dir else Path(__file__).parent.parent / "logs"
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = self._log_dir / "metrics.jsonl"
        self._entries: list[MetricEntry] = []

    def record(self, result: TaskResult):
        entry = MetricEntry(
            timestamp=time.time(),
            provider=result.response.provider if result.response else "",
            model_id=result.response.model_id if result.response else "",
            task_tier=result.mode_used.value,
            mode=result.mode_used.value,
            duration_ms=result.total_duration_ms,
            attempts=result.total_attempts,
            status=result.status.value,
            tokens_used=result.response.tokens_used if result.response else 0,
            is_fallback=result.response.is_fallback if result.response else False,
        )
        self._entries.append(entry)
        self._persist(entry)

    def _persist(self, entry: MetricEntry):
        with open(self._log_file, "a", encoding="utf-8") as f:
            data = {
                "timestamp": entry.timestamp,
                "provider": entry.provider,
                "model_id": entry.model_id,
                "mode": entry.mode,
                "duration_ms": entry.duration_ms,
                "attempts": entry.attempts,
                "status": entry.status,
                "tokens_used": entry.tokens_used,
                "is_fallback": entry.is_fallback,
            }
            f.write(json.dumps(data) + "\n")

    def get_stats(self) -> dict:
        if not self._entries:
            return {"total_calls": 0}

        total = len(self._entries)
        successes = sum(1 for e in self._entries if e.status == "success")
        fallbacks = sum(1 for e in self._entries if e.is_fallback)
        avg_duration = sum(e.duration_ms for e in self._entries) / total
        avg_attempts = sum(e.attempts for e in self._entries) / total

        by_provider = {}
        for e in self._entries:
            by_provider.setdefault(e.provider, 0)
            by_provider[e.provider] += 1

        by_model = {}
        for e in self._entries:
            by_model.setdefault(e.model_id, 0)
            by_model[e.model_id] += 1

        return {
            "total_calls": total,
            "success_rate": successes / total if total else 0,
            "fallback_rate": fallbacks / total if total else 0,
            "avg_duration_ms": round(avg_duration, 1),
            "avg_attempts": round(avg_attempts, 2),
            "by_provider": by_provider,
            "by_model": by_model,
        }

    def get_recent(self, n: int = 10) -> list[MetricEntry]:
        return self._entries[-n:]
