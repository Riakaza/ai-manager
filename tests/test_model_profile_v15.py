"""Tests for ModelProfile and ModelProfileRegistry (V15)."""

import json
import pytest
from unittest.mock import MagicMock

from core.model_profile import ModelProfile, ModelProfileRegistry, VALID_ROLES
from core.types import TaskTier, ModelInfo
from core.memory import ModelRanking


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_config():
    cfg = MagicMock()
    cfg.providers = {"gemini": {"enabled": True}, "qwen": {"enabled": False}}
    cfg.get_models_for_provider.side_effect = lambda p: (
        [ModelInfo(id="m1", provider="gemini", tier=TaskTier.MEDIUM, description="Test model")]
        if p == "gemini" else []
    )
    cfg._raw = {}
    return cfg


@pytest.fixture
def registry(mock_config):
    return ModelProfileRegistry(mock_config)


# ── ModelProfile dataclass tests ───────────────────────────────────────────────

def test_create_profile_defaults():
    """ModelProfile with only required fields uses correct defaults."""
    p = ModelProfile(model_id="test-model", provider="gemini")
    assert p.version == "1.0"
    assert p.estimated_cost_per_1k_tokens == 0.0
    assert p.speed_score == 50
    assert p.max_context_tokens == 8192
    assert p.specialties == []
    assert p.roles == {}
    assert p.preferred_categories == []
    assert p.availability == 1.0
    assert p.tier == TaskTier.MEDIUM
    assert p.description == ""


def test_create_profile_full():
    """ModelProfile with all fields set stores them correctly."""
    p = ModelProfile(
        model_id="gemini-flash",
        provider="gemini",
        version="2.0",
        estimated_cost_per_1k_tokens=0.002,
        speed_score=85,
        max_context_tokens=32768,
        specialties=["code", "reasoning"],
        roles={"code_generation": 90.0, "debugging": 80.0},
        preferred_categories=["backend", "devops"],
        availability=0.99,
        tier=TaskTier.HIGH,
        description="Fast and capable",
    )
    assert p.model_id == "gemini-flash"
    assert p.speed_score == 85
    assert "code" in p.specialties
    assert p.roles["code_generation"] == 90.0
    assert p.tier == TaskTier.HIGH


def test_profile_availability_bounds():
    """__post_init__ clamps availability to [0, 1]."""
    p_high = ModelProfile(model_id="m", provider="p", availability=1.5)
    p_low = ModelProfile(model_id="m", provider="p", availability=-0.5)
    assert p_high.availability == 1.0
    assert p_low.availability == 0.0


def test_roles_all_valid():
    """All roles in a ModelProfile.roles dict are from VALID_ROLES."""
    p = ModelProfile(
        model_id="m",
        provider="p",
        roles={"code_generation": 100.0, "debugging": 75.0},
    )
    for role in p.roles:
        assert role in VALID_ROLES


# ── Registry construction tests ────────────────────────────────────────────────

def test_registry_loads_from_config(mock_config):
    """Registry iterates providers and creates a profile for each model."""
    reg = ModelProfileRegistry(mock_config)
    ids = [p.model_id for p in reg.get_all_profiles()]
    assert "m1" in ids


def test_registry_auto_creates_defaults(mock_config):
    """Models without explicit profiles get auto-created default profiles."""
    reg = ModelProfileRegistry(mock_config)
    profile = reg.get_profile("m1")
    assert profile is not None
    assert profile.tier == TaskTier.MEDIUM


def test_registry_with_multiple_providers():
    """Registry processes all providers, including disabled ones."""
    cfg = MagicMock()
    cfg.providers = {"gemini": {}, "qwen": {}}
    cfg.get_models_for_provider.side_effect = lambda p: [
        ModelInfo(id=f"{p}-model", provider=p, tier=TaskTier.LOW)
    ]
    cfg._raw = {}
    reg = ModelProfileRegistry(cfg)
    assert reg.get_profile("gemini-model") is not None
    assert reg.get_profile("qwen-model") is not None


# ── Profile retrieval tests ────────────────────────────────────────────────────

def test_get_profile_existing(registry):
    """get_profile returns the correct ModelProfile for a known model_id."""
    profile = registry.get_profile("m1")
    assert profile is not None
    assert profile.model_id == "m1"


def test_get_profile_nonexistent(registry):
    """get_profile returns None for an unknown model_id."""
    assert registry.get_profile("does-not-exist") is None


def test_get_all_profiles(registry):
    """get_all_profiles returns a list containing all registered profiles."""
    profiles = registry.get_all_profiles()
    assert len(profiles) == 1
    assert profiles[0].model_id == "m1"


# ── Role and specialty filter tests ───────────────────────────────────────────

def test_get_profiles_by_role(registry):
    """get_profiles_by_role returns profiles whose role score >= min_competence."""
    registry.get_profile("m1").roles = {"code_generation": 80.0}
    results = registry.get_profiles_by_role("code_generation", min_competence=70.0)
    assert len(results) == 1
    assert results[0].model_id == "m1"


def test_get_profiles_by_role_min_competence(registry):
    """get_profiles_by_role filters out profiles below the min_competence threshold."""
    registry.get_profile("m1").roles = {"code_generation": 30.0}
    results = registry.get_profiles_by_role("code_generation", min_competence=50.0)
    assert len(results) == 0


def test_get_profiles_by_specialty(registry):
    """get_profiles_by_specialty returns only profiles with the requested specialty."""
    registry.get_profile("m1").specialties = ["math", "reasoning"]
    results = registry.get_profiles_by_specialty("math")
    assert len(results) == 1
    results_missing = registry.get_profiles_by_specialty("vision")
    assert len(results_missing) == 0


# ── create_default_profile tests ──────────────────────────────────────────────

def test_create_default_profile(registry):
    """create_default_profile maps tier to correct speed_score."""
    high_info = ModelInfo(id="h", provider="p", tier=TaskTier.HIGH)
    medium_info = ModelInfo(id="m", provider="p", tier=TaskTier.MEDIUM)
    low_info = ModelInfo(id="l", provider="p", tier=TaskTier.LOW)

    assert registry.create_default_profile(high_info).speed_score == 60
    assert registry.create_default_profile(medium_info).speed_score == 75
    assert registry.create_default_profile(low_info).speed_score == 90


def test_create_default_profile_has_all_valid_roles(registry):
    """Default profile roles dict contains all VALID_ROLES with score 50."""
    info = ModelInfo(id="new", provider="p", tier=TaskTier.MEDIUM)
    p = registry.create_default_profile(info)
    assert set(p.roles.keys()) == VALID_ROLES
    for score in p.roles.values():
        assert score == 50.0


# ── enrich_from_history tests ─────────────────────────────────────────────────

def test_enrich_from_history(mock_config):
    """enrich_from_history updates speed_score and availability from PerformanceMemory."""
    mem = MagicMock()
    mem.get_model_stats.return_value = ModelRanking(
        model_id="m1",
        provider="gemini",
        avg_score=85.0,
        success_rate=0.95,
        avg_duration_ms=2000,
        avg_iterations=1.2,
        total_tasks=50,
        speed_score=90.0,
        reliability=0.95,
    )
    reg = ModelProfileRegistry(mock_config, memory=mem)
    reg.enrich_from_history("m1")
    p = reg.get_profile("m1")
    assert p.speed_score == 90
    assert p.availability == pytest.approx(0.95)


def test_enrich_from_history_no_memory(registry):
    """enrich_from_history is a no-op when memory is None."""
    registry.memory = None
    registry.enrich_from_history("m1")  # Should not raise
    p = registry.get_profile("m1")
    assert p is not None


def test_enrich_from_history_unknown_model(mock_config):
    """enrich_from_history does nothing for an unregistered model."""
    mem = MagicMock()
    mem.get_model_stats.return_value = None
    reg = ModelProfileRegistry(mock_config, memory=mem)
    reg.enrich_from_history("ghost-model")  # Should not raise


# ── to_json tests ─────────────────────────────────────────────────────────────

def test_to_json(registry):
    """to_json produces valid JSON with model_id and tier as string."""
    json_str = registry.to_json("m1")
    data = json.loads(json_str)
    assert data["model_id"] == "m1"
    assert data["tier"] == "medium"


def test_to_json_nonexistent(registry):
    """to_json returns '{}' for an unknown model_id."""
    result = registry.to_json("ghost")
    assert result == "{}"
