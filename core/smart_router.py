"""Smart Router V2 — intelligent model selection with health, rate limits, and exploration.

Extends TaskRouter by integrating:
- HealthMonitor: avoids unhealthy/degraded providers
- RateLimiter: respects rate limits before selecting
- ExplorationEngine: balances exploitation vs exploration
- ModelProfiles: considers model specialties and roles

The router answers: "What is the best model for THIS specific task?"
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from core.config import Config
from core.registry import ModelRegistry
from core.memory import PerformanceMemory
from core.router import TaskRouter, RoutingScore, RoutingDecision
from core.types import ModelInfo, TaskRequest, TaskTier
from core.exploration import ExplorationEngine, ExplorationDecision
from core.health_monitor import HealthMonitor, HealthLevel
from core.rate_limiter import RateLimiter
from core.provider_registry import ProviderRegistry

logger = logging.getLogger("orchestrator.smart_router")


# Category keywords used for profile-match scoring heuristics
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "code": ["code", "python", "javascript", "typescript", "rust", "java", "c++", "programming", "debug", "function"],
    "writing": ["write", "essay", "blog", "article", "story", "creative", "draft", "copywriting"],
    "analysis": ["analyze", "analyse", "compare", "explain", "summarize", "evaluate", "review", "assess"],
    "math": ["math", "calcul", "equation", "algebra", "statistics", "probability", "formula"],
    "translation": ["translate", "traduct", "french", "spanish", "german", "chinese", "multilingual"],
    "reasoning": ["reason", "logic", "deduce", "infer", "step by step", "chain of thought"],
    "fast": ["quick", "fast", "brief", "short", "simple", "one-liner"],
}



@dataclass
class SmartRoutingDecision(RoutingDecision):
    """Extended routing decision with V2 metadata."""
    is_exploration: bool = False
    exploration_reason: str = ""
    health_status: str = "healthy"
    rate_limit_remaining: int = -1
    alternatives: list[str] = field(default_factory=list)
    ranking_position: int = 0
    estimated_impact: float = 0.0


class SmartRouterV2(TaskRouter):
    """Intelligent router that combines performance history with system health.

    Selection priority:
    1. User override (forced model/provider) — same as V1
    2. Exclude unavailable models (health check + rate limit check)
    3. Exploration decision (15% chance to try promising alternative)
    4. Adaptive scoring on remaining candidates (V1 scoring enhanced with profile data)
    5. Fallback

    Usage:
        router = SmartRouterV2(
            config=config,
            registry=registry,
            memory=memory,
            health_monitor=monitor,
            rate_limiter=limiter,
            exploration=engine,
        )
        decision = router.route_smart(request)
    """

    # Enhanced weights (adds health and profile to V1 weights)
    SMART_WEIGHTS = {
        "history": 0.25,
        "expertise": 0.20,
        "speed": 0.08,
        "cost": 0.08,
        "quota": 0.07,
        "reliability": 0.12,
        "health": 0.10,
        "profile_match": 0.10,
    }

    def __init__(
        self,
        config: Config,
        registry: ModelRegistry,
        memory: Optional[PerformanceMemory] = None,
        health_monitor: Optional[HealthMonitor] = None,
        rate_limiter: Optional[RateLimiter] = None,
        exploration: Optional[ExplorationEngine] = None,
        provider_registry: Optional[ProviderRegistry] = None,
    ):
        super().__init__(config, registry, memory)
        self._health = health_monitor
        self._rate_limiter = rate_limiter
        self._exploration = exploration
        self._provider_registry = provider_registry

    # ─── Public API ────────────────────────────────────────────────────────

    def route_smart(self, request: TaskRequest) -> SmartRoutingDecision:
        """Route with full V2 intelligence.

        Steps:
        1. Check user override
        2. Get all models, filter by health and rate limits
        3. Check exploration engine
        4. Score remaining candidates
        5. Build decision with full explanation
        """
        # 1. User override (delegate to parent, then wrap)
        if request.preferred_model:
            model = self._registry.get_model(request.preferred_model)
            if model and not self._registry.is_quota_likely_exceeded(model.id):
                logger.info(
                    "[SmartRouterV2] user_override → %s/%s", model.provider, model.id
                )
                return self._build_smart_decision(
                    model=model,
                    scores=[],
                    reason=f"Model forced by user: {model.id}",
                    method="user_override",
                )

        if request.preferred_provider:
            models = self._registry.get_models_by_provider(request.preferred_provider)
            model = self._pick_best_from_list(models, request.tier)
            if model:
                logger.info(
                    "[SmartRouterV2] provider_override → %s/%s", model.provider, model.id
                )
                return self._build_smart_decision(
                    model=model,
                    scores=[],
                    reason=f"Provider forced: {request.preferred_provider}",
                    method="provider_override",
                )

        # 2. Gather candidates and apply V2 filters
        all_models = self._registry.get_all_models()
        available = [m for m in all_models if not self._registry.is_quota_likely_exceeded(m.id)]

        candidates = self._filter_by_health(available)
        candidates = self._filter_by_rate_limit(candidates)

        if not candidates:
            # Graceful fallback: use quota-only filter
            logger.warning("[SmartRouterV2] all models filtered out — falling back to quota check only")
            candidates = available if available else all_models

        # 3. Exploration
        category = request.metadata.get("category", "")
        difficulty = request.metadata.get("difficulty", "")

        exploration_decision = self._check_exploration(candidates, request)
        if exploration_decision is not None:
            return exploration_decision

        # 4. Adaptive scoring
        scores = self._score_candidates(candidates, category, difficulty)

        if scores:
            best_score = scores[0]
            model = self._registry.get_model(best_score.model_id)
            if model:
                alternatives = [s.model_id for s in scores[1:4]]
                logger.info(
                    "[SmartRouterV2] adaptive_scoring → %s/%s (score=%.1f) | category=%s | alts=%s",
                    model.provider, model.id, best_score.total_score, category, alternatives,
                )
                decision = self._build_smart_decision(
                    model=model,
                    scores=scores,
                    reason="; ".join(best_score.reasons[:3]) or "smart adaptive scoring",
                    method="smart_adaptive_scoring",
                )
                decision.alternatives = alternatives
                decision.ranking_position = 0
                decision.estimated_impact = best_score.total_score / 100.0
                return decision

        # 5. Fallback
        fallback_model = candidates[0] if candidates else all_models[0]
        logger.info(
            "[SmartRouterV2] fallback → %s/%s", fallback_model.provider, fallback_model.id
        )
        return self._build_smart_decision(
            model=fallback_model,
            scores=[],
            reason="Fallback: no specific model found",
            method="fallback",
        )

    def get_available_models(self) -> list[ModelInfo]:
        """Get models that are healthy and not rate-limited."""
        all_models = self._registry.get_all_models()
        available = [m for m in all_models if not self._registry.is_quota_likely_exceeded(m.id)]
        filtered = self._filter_by_health(available)
        filtered = self._filter_by_rate_limit(filtered)
        return filtered

    def get_excluded_models(self) -> dict[str, str]:
        """Get dict of model_id -> reason for exclusion."""
        excluded: dict[str, str] = {}
        all_models = self._registry.get_all_models()

        for model in all_models:
            # Quota
            if self._registry.is_quota_likely_exceeded(model.id):
                excluded[model.id] = "quota_exceeded"
                continue
            # Health
            if self._health and not self._health.is_model_available(model.provider, model.id):
                excluded[model.id] = "unhealthy"
                continue
            # Rate limit
            if self._rate_limiter:
                status = self._rate_limiter.check(model.provider, model.id)
                if not status.is_allowed:
                    excluded[model.id] = "rate_limited"

        return excluded

    # ─── Filters ───────────────────────────────────────────────────────────

    def _filter_by_health(self, models: list[ModelInfo]) -> list[ModelInfo]:
        """Remove models with unhealthy providers."""
        if not self._health:
            return models

        result = []
        for model in models:
            if self._health.is_model_available(model.provider, model.id):
                result.append(model)
            else:
                logger.debug(
                    "[SmartRouterV2] excluding %s/%s: unhealthy", model.provider, model.id
                )
        return result

    def _filter_by_rate_limit(self, models: list[ModelInfo]) -> list[ModelInfo]:
        """Remove models that are currently rate-limited."""
        if not self._rate_limiter:
            return models

        result = []
        for model in models:
            status = self._rate_limiter.check(model.provider, model.id)
            if status.is_allowed:
                result.append(model)
            else:
                logger.debug(
                    "[SmartRouterV2] excluding %s/%s: rate limited (wait=%.1fs)",
                    model.provider, model.id, status.wait_seconds,
                )
        return result

    # ─── Exploration ───────────────────────────────────────────────────────

    def _check_exploration(
        self, candidates: list[ModelInfo], request: TaskRequest
    ) -> Optional[SmartRoutingDecision]:
        """Check if exploration engine wants to try a different model.

        Returns a decision if exploration selects a model, None otherwise.
        """
        if not self._exploration:
            return None

        category = request.metadata.get("category", "")
        candidate_ids = [m.id for m in candidates]

        try:
            exp_decision: ExplorationDecision = self._exploration.select(
                category=category,
                exclude=None,  # exploration engine manages its own arms
            )
        except ValueError:
            # No arms registered yet
            return None

        if not exp_decision.is_exploration:
            return None

        # Look up the selected model in candidates first, then in registry
        model = None
        for m in candidates:
            if m.id == exp_decision.model_id:
                model = m
                break
        if model is None:
            model = self._registry.get_model(exp_decision.model_id)
        if model is None:
            return None

        logger.info(
            "[SmartRouterV2] exploration → %s/%s (reason=%s)",
            model.provider, model.id, exp_decision.reason,
        )

        decision = self._build_smart_decision(
            model=model,
            scores=[],
            reason=f"Exploration: {exp_decision.reason}",
            method="exploration",
            is_exploration=True,
            exploration_reason=exp_decision.reason,
        )
        decision.alternatives = [mid for mid in exp_decision.alternatives if mid in candidate_ids]
        return decision

    # ─── Scoring ───────────────────────────────────────────────────────────

    def _score_candidates(
        self, candidates: list[ModelInfo], category: str, difficulty: str
    ) -> list[RoutingScore]:
        """Score all candidate models using SMART_WEIGHTS."""
        scores = []
        for model in candidates:
            score = self._score_with_health(model, category, difficulty)
            scores.append(score)
        scores.sort(key=lambda s: s.total_score, reverse=True)
        return scores

    def _score_with_health(self, model: ModelInfo, category: str, difficulty: str) -> RoutingScore:
        """Enhanced scoring that includes health and profile matching."""
        # Reuse parent's individual scorers
        history = self._score_history(model.id, category, difficulty)
        expertise = self._score_expertise(model.id, category)
        speed = self._score_speed(model.id)
        cost = self._score_cost(model)
        quota = self._score_quota(model)
        reliability = self._score_reliability(model.id, category)
        health = self._score_health(model)
        profile = self._score_profile_match(model, category)

        w = self.SMART_WEIGHTS
        total = (
            history * w["history"]
            + expertise * w["expertise"]
            + speed * w["speed"]
            + cost * w["cost"]
            + quota * w["quota"]
            + reliability * w["reliability"]
            + health * w["health"]
            + profile * w["profile_match"]
        )

        reasons = self._build_reasons(model, history, expertise, speed, cost, quota, reliability)
        if health >= 90:
            reasons.append("fully healthy")
        elif health < 50:
            reasons.append("degraded health")
        if profile >= 70:
            reasons.append(f"good profile match ({category})")

        return RoutingScore(
            model_id=model.id,
            provider=model.provider,
            total_score=round(total, 1),
            history_score=round(history, 1),
            expertise_score=round(expertise, 1),
            speed_score=round(speed, 1),
            cost_score=round(cost, 1),
            quota_score=round(quota, 1),
            reliability_score=round(reliability, 1),
            reasons=reasons,
        )

    def _score_health(self, model: ModelInfo) -> float:
        """Score based on provider health (0-100)."""
        if not self._health:
            return 75.0  # neutral default when no monitor

        health = self._health.get_health(model.provider, model.id)

        if health.level == HealthLevel.HEALTHY:
            return health.health_score  # 70-100
        if health.level == HealthLevel.DEGRADED:
            # Scale degraded range (30-70) to (30-65) to discourage slightly
            return max(30.0, health.health_score * 0.9)
        # UNHEALTHY: should have been filtered already, but handle gracefully
        return 10.0

    def _score_profile_match(self, model: ModelInfo, category: str) -> float:
        """Score based on how well model profile matches the task category (0-100).

        Uses ProviderRegistry for specialties (dynamic, config-driven).
        Falls back to model-level specialties from ModelRegistry if no ProviderRegistry.
        """
        if not category:
            return 50.0

        cat_lower = category.lower()
        matched_cat = None
        for key, keywords in _CATEGORY_KEYWORDS.items():
            if any(kw in cat_lower for kw in keywords) or cat_lower == key:
                matched_cat = key
                break

        if matched_cat is None:
            return 50.0

        # Get specialties from ProviderRegistry (config-driven, no hardcode)
        provider_specs: list[str] = []
        model_specs: list[str] = []

        if self._provider_registry:
            provider_specs = self._provider_registry.get_provider_specialties(model.provider)
            model_specs = self._provider_registry.get_model_specialties(model.id)

        if matched_cat in model_specs:
            return 90.0

        if matched_cat in provider_specs:
            return 85.0

        related = {
            "code": ["reasoning", "analysis"],
            "analysis": ["reasoning", "writing"],
            "reasoning": ["code", "analysis"],
            "math": ["reasoning", "code"],
            "writing": ["analysis"],
            "fast": [],
            "translation": ["writing"],
        }
        all_specs = set(provider_specs + model_specs)
        for rel_cat in related.get(matched_cat, []):
            if rel_cat in all_specs:
                return 65.0

        return 40.0

    # ─── Decision builder ──────────────────────────────────────────────────

    def _build_smart_decision(
        self,
        model: ModelInfo,
        scores: list[RoutingScore],
        reason: str,
        method: str,
        is_exploration: bool = False,
        exploration_reason: str = "",
    ) -> SmartRoutingDecision:
        """Build a complete SmartRoutingDecision."""
        # Determine health status string
        health_status = "healthy"
        if self._health:
            h = self._health.get_health(model.provider, model.id)
            health_status = h.level.value

        # Determine rate limit remaining
        rate_limit_remaining = -1
        if self._rate_limiter:
            status = self._rate_limiter.check(model.provider, model.id)
            rate_limit_remaining = status.rpm_remaining

        return SmartRoutingDecision(
            model=model,
            scores=scores,
            reason=reason,
            decision_method=method,
            is_exploration=is_exploration,
            exploration_reason=exploration_reason,
            health_status=health_status,
            rate_limit_remaining=rate_limit_remaining,
            alternatives=[],
            ranking_position=0,
            estimated_impact=0.0,
        )
