"""Category Ranking V15 — dynamic per-category model leaderboards.

Builds and maintains real-time rankings for each task category.
Rankings are time-weighted (recent performance matters more).
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from core.memory_v2 import PerformanceMemoryV2, ModelCategoryStats

logger = logging.getLogger("orchestrator.category_ranking")


# All supported categories
CATEGORIES = [
    "code_generation", "debugging", "architecture", "security",
    "backend", "frontend", "sql", "documentation",
    "devops", "reasoning", "creativity", "testing",
]


@dataclass
class RankedModel:
    """A model's position in a category ranking."""
    rank: int
    model_id: str
    provider: str
    score: float            # composite ranking score
    success_rate: float
    avg_score: float
    avg_time_ms: float
    total_tasks: int
    confidence: float
    trend: str = "stable"   # "improving", "declining", "stable"


@dataclass
class CategoryLeaderboard:
    """Complete leaderboard for one category."""
    category: str
    models: list[RankedModel] = field(default_factory=list)
    last_updated: float = 0.0

    @property
    def leader(self) -> Optional[str]:
        return self.models[0].model_id if self.models else None

    @property
    def top_n(self) -> list[str]:
        return [m.model_id for m in self.models[:3]]


class CategoryRankingEngine:
    """Manages dynamic per-category model rankings.

    Usage:
        engine = CategoryRankingEngine(memory_v2)

        leaderboard = engine.get_leaderboard("code_generation")
        top_model = engine.get_best_model("debugging")
        all_rankings = engine.get_all_rankings()
    """

    DECAY_FACTOR = 0.95  # same as PerformanceMemory
    MIN_TASKS_FOR_RANKING = 3
    CACHE_TTL = 60.0  # seconds before a leaderboard is considered stale

    def __init__(self, memory: PerformanceMemoryV2):
        self._memory = memory
        self._leaderboards: dict[str, CategoryLeaderboard] = {}

    # ─── Public API ─────────────────────────────────────────────────────

    def get_leaderboard(self, category: str) -> CategoryLeaderboard:
        """Get the current leaderboard for a category.

        Recomputes if stale (>60s old) or not cached.
        """
        now = time.time()
        cached = self._leaderboards.get(category)
        if cached is None or (now - cached.last_updated) > self.CACHE_TTL:
            leaderboard = self._compute_leaderboard(category)
            self._leaderboards[category] = leaderboard
            return leaderboard
        return cached

    def get_best_model(self, category: str) -> Optional[str]:
        """Get the best model_id for a category."""
        lb = self.get_leaderboard(category)
        return lb.leader

    def get_model_rank(self, model_id: str, category: str) -> Optional[int]:
        """Get a model's rank in a specific category (1-indexed)."""
        lb = self.get_leaderboard(category)
        for ranked in lb.models:
            if ranked.model_id == model_id:
                return ranked.rank
        return None

    def get_model_rankings(self, model_id: str) -> dict[str, int]:
        """Get a model's rank across all categories it appears in."""
        result: dict[str, int] = {}
        categories = self._memory.get_all_categories()
        for cat in categories:
            rank = self.get_model_rank(model_id, cat)
            if rank is not None:
                result[cat] = rank
        return result

    def get_all_rankings(self) -> dict[str, CategoryLeaderboard]:
        """Get leaderboards for all categories."""
        categories = self._memory.get_all_categories()
        # Also include CATEGORIES constants that have data
        all_cats = set(categories) | set(CATEGORIES)
        result: dict[str, CategoryLeaderboard] = {}
        for cat in all_cats:
            lb = self.get_leaderboard(cat)
            if lb.models:  # only include non-empty leaderboards
                result[cat] = lb
        return result

    def get_ranking_delta(self, model_id: str, category: str, new_score: float) -> float:
        """Estimate how a new score would affect this model's ranking position.

        Returns delta: negative = would drop, positive = would rise.
        """
        lb = self.get_leaderboard(category)
        if not lb.models:
            return 0.0

        # Find current rank
        current_rank: Optional[int] = None
        current_composite: Optional[float] = None
        for ranked in lb.models:
            if ranked.model_id == model_id:
                current_rank = ranked.rank
                current_composite = ranked.score
                break

        # Get current stats to estimate the new composite score
        stats = self._memory.get_category_stats(model_id, category)
        if stats is None:
            # Model not in this category yet — it would enter at rank len+1
            return 0.0

        # Simulate what the new composite would be with one more task
        simulated_stats = ModelCategoryStats(
            model_id=stats.model_id,
            category=stats.category,
            total_tasks=stats.total_tasks + 1,
            success_count=stats.success_count + (1 if new_score >= 50 else 0),
            failure_count=stats.failure_count + (0 if new_score >= 50 else 1),
            total_score=stats.total_score + new_score,
            total_judge_score=stats.total_judge_score,
            total_duration_ms=stats.total_duration_ms,
            total_iterations=stats.total_iterations,
            total_cost=stats.total_cost,
            total_tokens=stats.total_tokens,
        )
        new_composite = self._compute_ranking_score(simulated_stats)

        if current_rank is None:
            # Not yet ranked — returning 0 delta
            return 0.0

        # Count how many models beat the new composite
        new_rank = 1
        for ranked in lb.models:
            if ranked.model_id == model_id:
                continue
            if ranked.score > new_composite:
                new_rank += 1

        delta = current_rank - new_rank  # positive = moved up (lower number)
        return float(delta)

    def force_refresh(self, category: Optional[str] = None) -> None:
        """Force recomputation of rankings."""
        if category is not None:
            if category in self._leaderboards:
                del self._leaderboards[category]
        else:
            self._leaderboards.clear()

    def get_summary(self) -> dict:
        """Get summary of all rankings (leaders per category)."""
        all_rankings = self.get_all_rankings()
        return {
            cat: {
                "leader": lb.leader,
                "top_n": lb.top_n,
                "total_models": len(lb.models),
            }
            for cat, lb in all_rankings.items()
        }

    # ─── Internal computation ────────────────────────────────────────────

    def _compute_leaderboard(self, category: str) -> CategoryLeaderboard:
        """Compute ranking for a category from memory data."""
        ranking_list = self._memory.get_category_ranking(
            category, min_tasks=self.MIN_TASKS_FOR_RANKING
        )

        ranked_models: list[RankedModel] = []
        for rank_idx, stats in enumerate(ranking_list, start=1):
            composite = self._compute_ranking_score(stats)
            trend = self._detect_trend(stats.model_id, category)
            ranked_models.append(
                RankedModel(
                    rank=rank_idx,
                    model_id=stats.model_id,
                    provider=self._get_provider(stats.model_id),
                    score=round(composite, 2),
                    success_rate=round(stats.success_rate, 3),
                    avg_score=round(stats.average_score, 1),
                    avg_time_ms=round(stats.average_time_ms, 0),
                    total_tasks=stats.total_tasks,
                    confidence=round(stats.confidence_score, 3),
                    trend=trend,
                )
            )

        # Sort by composite score descending and re-assign ranks
        ranked_models.sort(key=lambda m: m.score, reverse=True)
        for i, m in enumerate(ranked_models, start=1):
            m.rank = i

        return CategoryLeaderboard(
            category=category,
            models=ranked_models,
            last_updated=time.time(),
        )

    def _compute_ranking_score(self, stats: ModelCategoryStats) -> float:
        """Compute composite ranking score.

        Formula: (avg_score * 0.4 + success_rate * 100 * 0.3 +
                  speed_score * 0.1 + confidence * 100 * 0.2)
        where speed_score = 100 - min(100, avg_time_ms / 100)
        """
        avg_score = stats.average_score
        success_component = stats.success_rate * 100
        speed_score = 100.0 - min(100.0, stats.average_time_ms / 100.0)
        confidence_component = stats.confidence_score * 100

        return (
            avg_score * 0.4
            + success_component * 0.3
            + speed_score * 0.1
            + confidence_component * 0.2
        )

    def _detect_trend(self, model_id: str, category: str) -> str:
        """Detect if model performance is improving, declining, or stable."""
        # Pull all raw records for this model/category from memory
        records = [
            r
            for r in self._memory._records
            if r.model_id == model_id and r.task_category == category
        ]
        if len(records) < 6:
            return "stable"

        recent = records[-5:]
        older = records[-10:-5]
        if not older:
            return "stable"

        recent_avg = sum(r.score for r in recent) / len(recent)
        older_avg = sum(r.score for r in older) / len(older)
        delta = recent_avg - older_avg

        if delta > 5:
            return "improving"
        if delta < -5:
            return "declining"
        return "stable"

    def _get_provider(self, model_id: str) -> str:
        """Retrieve the provider for a model from the first matching record."""
        for r in self._memory._records:
            if r.model_id == model_id:
                return r.provider
        return "unknown"
