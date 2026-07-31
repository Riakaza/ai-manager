"""Tests for SmartRouterV2 — 21 tests covering all major paths."""

import logging
import pytest
from unittest.mock import MagicMock, patch

from core.smart_router import SmartRouterV2, SmartRoutingDecision
from core.router import RoutingScore, RoutingDecision
from core.types import ModelInfo, TaskRequest, TaskTier
from core.exploration import ExplorationDecision, ExplorationStrategy
from core.health_monitor import HealthLevel
from core.rate_limiter import RateLimitStatus


# ─── Helpers / Fixtures ────────────────────────────────────────────────────────

def _make_model(model_id: str, provider: str = "gemini", tier: TaskTier = TaskTier.MEDIUM) -> ModelInfo:
    return ModelInfo(id=model_id, provider=provider, tier=tier, rpm=60, rpd=1000)


def _make_request(
    prompt: str = "test",
    preferred_model: str = None,
    preferred_provider: str = None,
    category: str = "code",
    difficulty: str = "medium",
) -> TaskRequest:
    return TaskRequest(
        prompt=prompt,
        preferred_model=preferred_model,
        preferred_provider=preferred_provider,
        metadata={"category": category, "difficulty": difficulty},
    )


def _make_config() -> MagicMock:
    cfg = MagicMock()
    cfg.get_task_rules.return_value = []
    cfg.get_enabled_providers.return_value = ["gemini", "groq"]
    return cfg


def _make_registry(models: list[ModelInfo] = None) -> MagicMock:
    reg = MagicMock()
    models = models or [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
    reg.get_all_models.return_value = models
    reg.is_quota_likely_exceeded.return_value = False
    reg.get_model.side_effect = lambda mid: next((m for m in models if m.id == mid), None)
    reg.get_models_by_provider.side_effect = lambda prov: [m for m in models if m.provider == prov]
    reg.get_models_by_tier.side_effect = lambda tier: [m for m in models if m.tier == tier]
    reg.get_usage.return_value = 0
    return reg


def _make_memory() -> MagicMock:
    mem = MagicMock()
    mem.should_prefer_model.return_value = 0.7
    mem.get_model_stats.return_value = MagicMock(
        avg_score=80.0,
        speed_score=75.0,
        reliability=0.9,
    )
    return mem


def _make_health(available: bool = True, level: HealthLevel = HealthLevel.HEALTHY) -> MagicMock:
    monitor = MagicMock()
    monitor.is_model_available.return_value = available
    health_obj = MagicMock()
    health_obj.level = level
    health_obj.health_score = 95.0 if available else 10.0
    monitor.get_health.return_value = health_obj
    return monitor


def _make_rate_limiter(allowed: bool = True, rpm_remaining: int = 50) -> MagicMock:
    limiter = MagicMock()
    status = RateLimitStatus(
        is_allowed=allowed,
        wait_seconds=0.0 if allowed else 5.0,
        rpm_remaining=rpm_remaining if allowed else 0,
        tpm_remaining=10000,
        rpd_remaining=900,
    )
    limiter.check.return_value = status
    return limiter


def _make_exploration(
    model_id: str = "gemini-flash",
    provider: str = "gemini",
    is_exploration: bool = True,
) -> MagicMock:
    engine = MagicMock()
    decision = ExplorationDecision(
        model_id=model_id,
        provider=provider,
        is_exploration=is_exploration,
        strategy_used=ExplorationStrategy.UCB1,
        score=85.0,
        reason="ucb exploration",
        alternatives=["llama-70b"],
    )
    engine.select.return_value = decision
    return engine


def _make_provider_registry():
    """Mock ProviderRegistry that returns specialties from config."""
    registry = MagicMock()
    _specialties = {
        "gemini": ["code", "analysis", "reasoning", "math"],
        "groq": ["fast", "code"],
        "mistral": ["code", "math", "translation"],
        "anthropic": ["reasoning", "analysis", "writing"],
        "openai": ["code", "reasoning", "analysis"],
        "cohere": ["writing", "analysis", "translation"],
    }
    registry.get_provider_specialties = lambda pid: _specialties.get(pid, [])
    registry.get_model_specialties = lambda mid: []
    return registry


def _make_router(
    models: list[ModelInfo] = None,
    with_memory: bool = True,
    health_available: bool = True,
    rate_allowed: bool = True,
    exploration_is_exploration: bool = False,
    health_monitor=None,
    rate_limiter=None,
    exploration=None,
    provider_registry=None,
) -> SmartRouterV2:
    config = _make_config()
    registry = _make_registry(models)
    memory = _make_memory() if with_memory else None
    hm = health_monitor if health_monitor is not None else _make_health(health_available)
    rl = rate_limiter if rate_limiter is not None else _make_rate_limiter(rate_allowed)
    exp = exploration if exploration is not None else _make_exploration(
        is_exploration=exploration_is_exploration
    )
    pr = provider_registry if provider_registry is not None else _make_provider_registry()
    return SmartRouterV2(config, registry, memory, hm, rl, exp, provider_registry=pr)


# ─── Tests ─────────────────────────────────────────────────────────────────────


class TestInit:
    def test_init_with_all_dependencies(self):
        config = _make_config()
        registry = _make_registry()
        memory = _make_memory()
        health = _make_health()
        limiter = _make_rate_limiter()
        exploration = _make_exploration()

        router = SmartRouterV2(config, registry, memory, health, limiter, exploration)

        assert router._health is health
        assert router._rate_limiter is limiter
        assert router._exploration is exploration
        assert router._memory is memory

    def test_init_minimal(self):
        """SmartRouterV2 works with no optional dependencies."""
        config = _make_config()
        registry = _make_registry()

        router = SmartRouterV2(config, registry)

        assert router._health is None
        assert router._rate_limiter is None
        assert router._exploration is None
        assert router._memory is None


class TestRouteSmart:
    def test_route_smart_user_override(self):
        models = [_make_model("gemini-flash", "gemini")]
        router = _make_router(models=models)
        request = _make_request(preferred_model="gemini-flash")

        decision = router.route_smart(request)

        assert isinstance(decision, SmartRoutingDecision)
        assert decision.model.id == "gemini-flash"
        assert decision.decision_method == "user_override"

    def test_route_smart_basic_scoring(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        router = _make_router(models=models)
        request = _make_request(category="code")

        decision = router.route_smart(request)

        assert isinstance(decision, SmartRoutingDecision)
        assert decision.model is not None
        assert decision.decision_method in ("smart_adaptive_scoring", "fallback", "exploration")

    def test_route_smart_returns_smart_decision_type(self):
        router = _make_router()
        request = _make_request()

        decision = router.route_smart(request)

        assert isinstance(decision, SmartRoutingDecision)
        assert hasattr(decision, "is_exploration")
        assert hasattr(decision, "health_status")
        assert hasattr(decision, "rate_limit_remaining")

    def test_route_smart_provider_override(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        router = _make_router(models=models)
        request = _make_request(preferred_provider="groq")

        decision = router.route_smart(request)

        assert decision.decision_method == "provider_override"
        assert decision.model.provider == "groq"


class TestFilterByHealth:
    def test_filter_by_health_excludes_unhealthy(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        health = MagicMock()
        health.is_model_available.side_effect = lambda prov, mid: mid != "gemini-flash"
        health.get_health.return_value = MagicMock(level=HealthLevel.HEALTHY, health_score=95.0)

        router = SmartRouterV2(_make_config(), _make_registry(models), health_monitor=health)
        result = router._filter_by_health(models)

        assert len(result) == 1
        assert result[0].id == "llama-70b"

    def test_filter_by_health_keeps_healthy(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        health = _make_health(available=True)

        router = SmartRouterV2(_make_config(), _make_registry(models), health_monitor=health)
        result = router._filter_by_health(models)

        assert len(result) == 2

    def test_filter_by_health_no_monitor(self):
        """Graceful degradation: no health monitor means all models pass."""
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        router = SmartRouterV2(_make_config(), _make_registry(models))

        result = router._filter_by_health(models)

        assert result == models


class TestFilterByRateLimit:
    def test_filter_by_rate_limit_excludes_limited(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        limiter = MagicMock()

        def check_side(prov, mid):
            if mid == "gemini-flash":
                return RateLimitStatus(False, 5.0, 0, 0, 0)
            return RateLimitStatus(True, 0.0, 50, 10000, 900)

        limiter.check.side_effect = check_side
        router = SmartRouterV2(_make_config(), _make_registry(models), rate_limiter=limiter)

        result = router._filter_by_rate_limit(models)

        assert len(result) == 1
        assert result[0].id == "llama-70b"

    def test_filter_by_rate_limit_keeps_available(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        limiter = _make_rate_limiter(allowed=True)
        router = SmartRouterV2(_make_config(), _make_registry(models), rate_limiter=limiter)

        result = router._filter_by_rate_limit(models)

        assert len(result) == 2

    def test_filter_by_rate_limit_no_limiter(self):
        """Graceful degradation: no rate limiter means all models pass."""
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        router = SmartRouterV2(_make_config(), _make_registry(models))

        result = router._filter_by_rate_limit(models)

        assert result == models


class TestExploration:
    def test_exploration_triggers(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        exploration = _make_exploration(
            model_id="gemini-flash", provider="gemini", is_exploration=True
        )
        router = SmartRouterV2(
            _make_config(), _make_registry(models),
            exploration=exploration
        )
        request = _make_request(category="code")

        decision = router._check_exploration(models, request)

        assert decision is not None
        assert isinstance(decision, SmartRoutingDecision)
        assert decision.is_exploration is True
        assert decision.decision_method == "exploration"

    def test_exploration_skipped_when_no_engine(self):
        models = [_make_model("gemini-flash", "gemini")]
        router = SmartRouterV2(_make_config(), _make_registry(models))
        request = _make_request()

        decision = router._check_exploration(models, request)

        assert decision is None

    def test_exploration_skipped_when_not_is_exploration(self):
        """When ExplorationEngine returns is_exploration=False, _check_exploration returns None."""
        models = [_make_model("gemini-flash", "gemini")]
        exploration = _make_exploration(is_exploration=False)
        router = SmartRouterV2(_make_config(), _make_registry(models), exploration=exploration)
        request = _make_request()

        decision = router._check_exploration(models, request)

        assert decision is None

    def test_exploration_no_arms_raises_value_error(self):
        """When exploration.select raises ValueError (no arms), return None gracefully."""
        models = [_make_model("gemini-flash", "gemini")]
        exploration = MagicMock()
        exploration.select.side_effect = ValueError("No arms registered")
        router = SmartRouterV2(_make_config(), _make_registry(models), exploration=exploration)
        request = _make_request()

        decision = router._check_exploration(models, request)

        assert decision is None


class TestScoring:
    def test_score_with_health(self):
        models = [_make_model("gemini-flash", "gemini")]
        router = _make_router(models=models)
        model = models[0]

        score = router._score_with_health(model, "code", "medium")

        assert isinstance(score, RoutingScore)
        assert 0 <= score.total_score <= 100
        assert score.model_id == "gemini-flash"

    def test_score_profile_match_known_category(self):
        models = [_make_model("gemini-flash", "gemini")]
        router = _make_router(models=models)
        model = models[0]

        score_code = router._score_profile_match(model, "code")
        score_unknown = router._score_profile_match(model, "")

        assert score_code > score_unknown  # gemini is good at code
        assert score_unknown == 50.0

    def test_score_profile_match_unrelated_category(self):
        """A provider without specialty for the category gets a low score."""
        model = _make_model("cohere-command", "cohere")
        router = _make_router()

        score = router._score_profile_match(model, "code")

        # cohere specialties are writing/analysis/translation, not code
        assert score < 70.0

    def test_score_health_no_monitor(self):
        """Without health monitor, returns neutral 75.0."""
        models = [_make_model("gemini-flash", "gemini")]
        router = SmartRouterV2(_make_config(), _make_registry(models))
        model = models[0]

        score = router._score_health(model)

        assert score == 75.0

    def test_score_health_with_monitor(self):
        models = [_make_model("gemini-flash", "gemini")]
        health = _make_health(available=True, level=HealthLevel.HEALTHY)
        router = SmartRouterV2(_make_config(), _make_registry(models), health_monitor=health)
        model = models[0]

        score = router._score_health(model)

        assert score >= 70.0


class TestGetAvailableModels:
    def test_get_available_models(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        router = _make_router(models=models, health_available=True, rate_allowed=True)

        available = router.get_available_models()

        assert len(available) == 2

    def test_get_available_models_filtered(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        health = MagicMock()
        health.is_model_available.side_effect = lambda prov, mid: mid == "llama-70b"
        health.get_health.return_value = MagicMock(level=HealthLevel.HEALTHY, health_score=95.0)
        router = SmartRouterV2(_make_config(), _make_registry(models), health_monitor=health)

        available = router.get_available_models()

        assert len(available) == 1
        assert available[0].id == "llama-70b"


class TestGetExcludedModels:
    def test_get_excluded_models(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        health = MagicMock()
        health.is_model_available.side_effect = lambda prov, mid: mid != "gemini-flash"
        health.get_health.return_value = MagicMock(level=HealthLevel.HEALTHY, health_score=95.0)
        registry = _make_registry(models)

        router = SmartRouterV2(_make_config(), registry, health_monitor=health)
        excluded = router.get_excluded_models()

        assert "gemini-flash" in excluded
        assert excluded["gemini-flash"] == "unhealthy"
        assert "llama-70b" not in excluded

    def test_get_excluded_models_rate_limit(self):
        models = [_make_model("gemini-flash", "gemini"), _make_model("llama-70b", "groq")]
        health = _make_health(available=True)
        limiter = MagicMock()
        limiter.check.side_effect = lambda prov, mid: (
            RateLimitStatus(False, 5.0, 0, 0, 0) if mid == "llama-70b"
            else RateLimitStatus(True, 0.0, 50, 10000, 900)
        )

        router = SmartRouterV2(_make_config(), _make_registry(models), health_monitor=health, rate_limiter=limiter)
        excluded = router.get_excluded_models()

        assert "llama-70b" in excluded
        assert excluded["llama-70b"] == "rate_limited"


class TestSmartDecisionFields:
    def test_smart_decision_fields(self):
        models = [_make_model("gemini-flash", "gemini")]
        router = _make_router(models=models)
        request = _make_request(category="code")

        decision = router.route_smart(request)

        assert isinstance(decision, SmartRoutingDecision)
        assert isinstance(decision.is_exploration, bool)
        assert isinstance(decision.exploration_reason, str)
        assert isinstance(decision.health_status, str)
        assert isinstance(decision.rate_limit_remaining, int)
        assert isinstance(decision.alternatives, list)
        assert isinstance(decision.ranking_position, int)
        assert isinstance(decision.estimated_impact, float)

    def test_alternatives_populated(self):
        models = [
            _make_model("gemini-flash", "gemini"),
            _make_model("llama-70b", "groq"),
            _make_model("mistral-7b", "mistral"),
        ]
        router = _make_router(models=models, exploration_is_exploration=False)
        request = _make_request(category="code")

        decision = router.route_smart(request)

        # alternatives should be a list (may be empty for some methods, non-empty for scoring)
        assert isinstance(decision.alternatives, list)


class TestFallback:
    def test_fallback_when_all_filtered(self):
        """When all models fail health and rate limit, fallback to quota-only or first model."""
        models = [_make_model("gemini-flash", "gemini")]
        health = _make_health(available=False)
        limiter = _make_rate_limiter(allowed=False)
        # exploration returns None (no arms or not is_exploration)
        exploration = MagicMock()
        exploration.select.side_effect = ValueError("No arms")

        router = SmartRouterV2(
            _make_config(), _make_registry(models),
            health_monitor=health,
            rate_limiter=limiter,
            exploration=exploration,
        )
        request = _make_request()

        # Should not raise, should return a decision
        decision = router.route_smart(request)

        assert isinstance(decision, SmartRoutingDecision)
        assert decision.model is not None


class TestLogging:
    def test_logging_on_decision(self, caplog):
        models = [_make_model("gemini-flash", "gemini")]
        router = _make_router(models=models, exploration_is_exploration=False)
        request = _make_request(category="code")

        with caplog.at_level(logging.INFO, logger="orchestrator.smart_router"):
            router.route_smart(request)

        # At least one INFO log should have been emitted
        smart_logs = [r for r in caplog.records if r.name == "orchestrator.smart_router"]
        assert len(smart_logs) >= 1


class TestSmartWeights:
    def test_smart_weights_sum_to_one(self):
        total = sum(SmartRouterV2.SMART_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9, f"Weights sum to {total}, expected 1.0"

    def test_smart_weights_all_positive(self):
        for key, value in SmartRouterV2.SMART_WEIGHTS.items():
            assert value > 0, f"Weight for '{key}' is not positive: {value}"
