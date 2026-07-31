"""Performance Memory V2 — extended tracking with per-category aggregates.

Extends PerformanceMemory without modifying it. Adds:
- ExtendedPerformanceRecord with judge_score, tokens, cost, user_feedback
- Automatic computation of per-model/category statistics
- Category-specific ranking queries
"""

import logging
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import defaultdict

from core.memory import PerformanceMemory, PerformanceRecord

logger = logging.getLogger("orchestrator.memory_v2")


@dataclass
class ExtendedPerformanceRecord(PerformanceRecord):
    """Extended record with V2 fields."""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    judge_score: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost: float = 0.0
    user_feedback: Optional[str] = None
    blocking_count: int = 0


@dataclass
class ModelCategoryStats:
    """Aggregated stats for a model in a specific category."""
    model_id: str
    category: str
    total_tasks: int = 0
    success_count: int = 0
    failure_count: int = 0
    total_score: float = 0.0
    total_judge_score: float = 0.0
    total_duration_ms: float = 0.0
    total_iterations: int = 0
    total_cost: float = 0.0
    total_tokens: int = 0

    @property
    def success_rate(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.success_count / self.total_tasks

    @property
    def failure_rate(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.failure_count / self.total_tasks

    @property
    def average_score(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.total_score / self.total_tasks

    @property
    def average_judge_score(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.total_judge_score / self.total_tasks

    @property
    def average_time_ms(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.total_duration_ms / self.total_tasks

    @property
    def average_iterations(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.total_iterations / self.total_tasks

    @property
    def average_cost(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.total_cost / self.total_tasks

    @property
    def confidence_score(self) -> float:
        """Composite confidence: more data + higher success = higher confidence.

        Formula: min(1.0, tasks/10) * success_rate * min(1.0, avg_score/80)
        """
        data_factor = min(1.0, self.total_tasks / 10)
        score_factor = min(1.0, self.average_score / 80.0) if self.average_score > 0 else 0.0
        return data_factor * self.success_rate * score_factor


class PerformanceMemoryV2(PerformanceMemory):
    """Extended performance memory with per-category aggregates.

    Usage:
        memory = PerformanceMemoryV2(data_dir="data")
        memory.record_extended(ExtendedPerformanceRecord(...))

        stats = memory.get_category_stats("gemini-3.5-flash", "code")
        ranking = memory.get_category_ranking("code")
    """

    def __init__(self, data_dir: Optional[str] = None):
        super().__init__(data_dir)
        self._category_cache: dict[tuple[str, str], ModelCategoryStats] = {}
        self._rebuild_cache()

    # ─── Public V2 API ──────────────────────────────────────────────────

    def record_extended(self, entry: ExtendedPerformanceRecord) -> None:
        """Record an extended entry and update caches."""
        # Persist via the parent's record() which writes to JSONL
        self.record(entry)
        self._update_cache(entry)

    def get_category_stats(self, model_id: str, category: str) -> Optional[ModelCategoryStats]:
        """Get aggregated stats for a model in a category."""
        return self._category_cache.get((model_id, category))

    def get_model_categories(self, model_id: str) -> list[str]:
        """Get all categories a model has been used for."""
        return [
            cat
            for (mid, cat) in self._category_cache
            if mid == model_id
        ]

    def get_category_ranking(self, category: str, min_tasks: int = 3) -> list[ModelCategoryStats]:
        """Get models ranked by performance in a category.

        Returns list sorted by weighted score (success_rate * avg_score).
        Only includes models with >= min_tasks in that category.
        """
        candidates = [
            stats
            for (mid, cat), stats in self._category_cache.items()
            if cat == category and stats.total_tasks >= min_tasks
        ]
        candidates.sort(
            key=lambda s: s.success_rate * s.average_score,
            reverse=True,
        )
        return candidates

    def get_top_model_for_category(self, category: str, min_tasks: int = 3) -> Optional[str]:
        """Get the best model_id for a given category."""
        ranking = self.get_category_ranking(category, min_tasks)
        return ranking[0].model_id if ranking else None

    def get_global_stats(self, model_id: str) -> Optional[ModelCategoryStats]:
        """Get aggregated stats across all categories for a model."""
        model_stats = [
            stats
            for (mid, _cat), stats in self._category_cache.items()
            if mid == model_id
        ]
        if not model_stats:
            return None

        combined = ModelCategoryStats(model_id=model_id, category="__global__")
        for s in model_stats:
            combined.total_tasks += s.total_tasks
            combined.success_count += s.success_count
            combined.failure_count += s.failure_count
            combined.total_score += s.total_score
            combined.total_judge_score += s.total_judge_score
            combined.total_duration_ms += s.total_duration_ms
            combined.total_iterations += s.total_iterations
            combined.total_cost += s.total_cost
            combined.total_tokens += s.total_tokens
        return combined

    def get_all_categories(self) -> list[str]:
        """Get all known categories."""
        return list({cat for (_mid, cat) in self._category_cache})

    def get_confidence(self, model_id: str, category: str) -> float:
        """Get confidence score (0-1) for model in category."""
        stats = self.get_category_stats(model_id, category)
        if stats is None:
            return 0.0
        return stats.confidence_score

    # ─── Cache management ────────────────────────────────────────────────

    def _rebuild_cache(self) -> None:
        """Rebuild category cache from all records."""
        self._category_cache = {}
        for record in self._records:
            self._update_cache(record)

    def _update_cache(self, record: PerformanceRecord) -> None:
        """Update cache with a single new record."""
        key = (record.model_id, record.task_category)
        if key not in self._category_cache:
            self._category_cache[key] = ModelCategoryStats(
                model_id=record.model_id,
                category=record.task_category,
            )

        stats = self._category_cache[key]
        stats.total_tasks += 1
        if record.success:
            stats.success_count += 1
        else:
            stats.failure_count += 1
        stats.total_score += record.score
        stats.total_duration_ms += record.duration_ms
        stats.total_iterations += record.iterations

        # V2-specific fields (only present on ExtendedPerformanceRecord)
        if isinstance(record, ExtendedPerformanceRecord):
            stats.total_judge_score += record.judge_score
            stats.total_cost += record.estimated_cost
            stats.total_tokens += record.tokens_in + record.tokens_out
        else:
            # Fall back to cost_units from base record
            stats.total_cost += getattr(record, "cost_units", 0.0)
