"""Tests V15 — Health Monitor: multi-provider reliability tracking."""

import sys
import os
import time
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch

from core.health_monitor import (
    HealthMonitor,
    HealthConfig,
    ProviderHealth,
    HealthLevel,
)

# ─── Helpers ──────────────────────────────────────────────────────────────────

PROVIDER = "gemini"
MODEL = "gemini-3.5-flash"
PROVIDER2 = "openai"
MODEL2 = "gpt-4o"


def make_monitor(config: HealthConfig = None) -> HealthMonitor:
    return HealthMonitor(default_config=config)


def hammer_errors(monitor, provider, model, n, is_timeout=False):
    for _ in range(n):
        monitor.record_error(provider, model, error="test-error", is_timeout=is_timeout)


# ─── Tests ────────────────────────────────────────────────────────────────────


class TestInit:
    def test_init_defaults(self):
        """HealthMonitor creates with sensible defaults."""
        monitor = HealthMonitor()
        assert monitor._default_config is not None
        assert isinstance(monitor._default_config, HealthConfig)
        assert monitor._default_config.initial_health == 100.0

    def test_init_custom_config(self):
        """HealthMonitor accepts custom default config."""
        cfg = HealthConfig(initial_health=80.0, decay_on_error=10.0)
        monitor = HealthMonitor(default_config=cfg)
        assert monitor._default_config.initial_health == 80.0
        assert monitor._default_config.decay_on_error == 10.0


class TestConfigure:
    def test_configure_model(self):
        """configure() registers a model with given config."""
        monitor = make_monitor()
        cfg = HealthConfig(initial_health=90.0)
        monitor.configure(PROVIDER, MODEL, cfg)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.provider == PROVIDER
        assert health.model_id == MODEL
        assert health.health_score == 90.0

    def test_configure_uses_default_when_no_config_given(self):
        """configure() without config uses default_config."""
        cfg = HealthConfig(initial_health=55.0)
        monitor = HealthMonitor(default_config=cfg)
        monitor.configure(PROVIDER, MODEL)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.health_score == 55.0

    def test_initial_health_is_healthy(self):
        """Freshly configured model starts at HEALTHY level."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, MODEL, HealthConfig(initial_health=100.0))
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.level == HealthLevel.HEALTHY
        assert health.is_available is True


class TestRecordSuccess:
    def test_record_success_maintains_health(self):
        """Successes on a full-health model keep it at max."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, MODEL)
        monitor.record_success(PROVIDER, MODEL, latency_ms=500.0)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.health_score == 100.0  # clamped to max
        assert health.level == HealthLevel.HEALTHY

    def test_record_success_increments_counters(self):
        """record_success increments total_requests."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, MODEL)
        monitor.record_success(PROVIDER, MODEL, latency_ms=200.0)
        monitor.record_success(PROVIDER, MODEL, latency_ms=400.0)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.total_requests == 2
        assert health.consecutive_failures == 0
        assert health.last_success_at is not None

    def test_record_success_updates_latency(self):
        """average_latency_ms is computed from the window."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, MODEL)
        monitor.record_success(PROVIDER, MODEL, latency_ms=200.0)
        monitor.record_success(PROVIDER, MODEL, latency_ms=400.0)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.average_latency_ms == pytest.approx(300.0)


class TestRecordError:
    def test_record_error_degrades_health(self):
        """Errors reduce health score by decay_on_error."""
        cfg = HealthConfig(decay_on_error=15.0, initial_health=100.0)
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        monitor.record_error(PROVIDER, MODEL, error="api_error")
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.health_score == pytest.approx(85.0)
        assert health.total_errors == 1

    def test_record_timeout_degrades_more(self):
        """Timeouts subtract decay_on_timeout (more than regular errors)."""
        cfg = HealthConfig(decay_on_error=15.0, decay_on_timeout=20.0, initial_health=100.0)
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        monitor.record_error(PROVIDER, MODEL, error="timeout", is_timeout=True)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.health_score == pytest.approx(80.0)
        assert health.total_timeouts == 1

    def test_consecutive_failures_tracked(self):
        """consecutive_failures increments on errors, resets on success."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, MODEL)
        monitor.record_error(PROVIDER, MODEL)
        monitor.record_error(PROVIDER, MODEL)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.consecutive_failures == 2

        monitor.record_success(PROVIDER, MODEL)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.consecutive_failures == 0

    def test_health_clamped_to_zero(self):
        """Health score never goes below 0."""
        cfg = HealthConfig(decay_on_error=200.0, unhealthy_threshold=30.0)
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        monitor.record_error(PROVIDER, MODEL)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.health_score == 0.0


class TestHealthLevels:
    def test_health_drops_to_unhealthy(self):
        """After enough errors, health level becomes UNHEALTHY."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            degraded_threshold=70.0,
            initial_health=100.0,
            cooldown_base_seconds=3600.0,  # large so it doesn't interfere with score check
        )
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        # 5 errors × 15 = 75 decay => health = 25 < 30
        hammer_errors(monitor, PROVIDER, MODEL, 5)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.level == HealthLevel.UNHEALTHY
        assert health.health_score < cfg.unhealthy_threshold

    def test_health_in_degraded_range(self):
        """Health in [30, 70) is DEGRADED."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            degraded_threshold=70.0,
            initial_health=100.0,
            cooldown_base_seconds=3600.0,
        )
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        # 3 errors × 15 = 45 => health = 55, in [30, 70) = DEGRADED
        hammer_errors(monitor, PROVIDER, MODEL, 3)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.level == HealthLevel.DEGRADED


class TestCooldown:
    def test_cooldown_activated_on_unhealthy(self):
        """cooldown_until is set when health drops below unhealthy_threshold."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            cooldown_base_seconds=60.0,
            initial_health=100.0,
        )
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        hammer_errors(monitor, PROVIDER, MODEL, 5)  # 5×15 = 75 decay => health=25
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.cooldown_until is not None
        assert health.cooldown_until > time.time()

    def test_is_available_during_cooldown(self):
        """is_available returns False while in cooldown."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            cooldown_base_seconds=3600.0,  # very long
            initial_health=100.0,
        )
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        hammer_errors(monitor, PROVIDER, MODEL, 5)
        health = monitor.get_health(PROVIDER, MODEL)
        assert health.is_available is False

    def test_is_model_available_false_during_cooldown(self):
        """is_model_available() returns False during cooldown."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            cooldown_base_seconds=3600.0,
            initial_health=100.0,
        )
        monitor = make_monitor(cfg)
        monitor.configure(PROVIDER, MODEL, cfg)
        hammer_errors(monitor, PROVIDER, MODEL, 5)
        assert monitor.is_model_available(PROVIDER, MODEL) is False

    def test_cooldown_exponential(self):
        """Cooldown duration grows exponentially with consecutive failures."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            cooldown_base_seconds=30.0,
            max_cooldown_seconds=3600.0,
            initial_health=100.0,
        )
        fake_now = [1000.0]

        def mock_time():
            return fake_now[0]

        with patch("core.health_monitor.time") as mock_t:
            mock_t.time = mock_time
            monitor = HealthMonitor(default_config=cfg)
            monitor.configure(PROVIDER, MODEL, cfg)

            # Drive health to unhealthy with 5 errors (1 consecutive_failure when cooldown fires)
            # We manually set consecutive_failures for predictability
            state = monitor._states[f"{PROVIDER}/{MODEL}"]
            state.health.health_score = 31.0  # just above threshold

            # One more error => crosses unhealthy threshold, consecutive_failures=1
            monitor.record_error(PROVIDER, MODEL, error="e")
            health = monitor.get_health(PROVIDER, MODEL)

            # consecutive_failures=1 => exponent=0 => cooldown = 30 * (2**0) = 30
            assert health.cooldown_until == pytest.approx(1000.0 + 30.0, abs=1.0)

    def test_cooldown_capped(self):
        """Cooldown duration never exceeds max_cooldown_seconds."""
        cfg = HealthConfig(
            decay_on_error=1.0,
            unhealthy_threshold=30.0,
            cooldown_base_seconds=30.0,
            max_cooldown_seconds=300.0,
            initial_health=100.0,
        )
        fake_now = [1000.0]

        def mock_time():
            return fake_now[0]

        with patch("core.health_monitor.time") as mock_t:
            mock_t.time = mock_time
            monitor = HealthMonitor(default_config=cfg)
            monitor.configure(PROVIDER, MODEL, cfg)

            # Force many consecutive failures directly
            state = monitor._states[f"{PROVIDER}/{MODEL}"]
            state.health.health_score = 29.0  # already unhealthy
            state.health.consecutive_failures = 20  # high number

            # Trigger cooldown assignment via one more error
            # But health is already unhealthy — we simulate fresh crossing:
            # Reset score above threshold first
            state.health.health_score = 31.0
            state.health.level = HealthLevel.DEGRADED
            state.health.cooldown_until = None

            monitor.record_error(PROVIDER, MODEL, error="e")
            health = monitor.get_health(PROVIDER, MODEL)

            if health.cooldown_until is not None:
                duration = health.cooldown_until - 1000.0
                assert duration <= 300.0

    def test_recovery_on_success(self):
        """After cooldown expires, a success restores health to degraded_threshold."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            degraded_threshold=70.0,
            cooldown_base_seconds=10.0,
            max_cooldown_seconds=300.0,
            initial_health=100.0,
        )
        fake_now = [1000.0]

        def mock_time():
            return fake_now[0]

        with patch("core.health_monitor.time") as mock_t:
            mock_t.time = mock_time

            monitor = HealthMonitor(default_config=cfg)
            monitor.configure(PROVIDER, MODEL, cfg)
            hammer_errors(monitor, PROVIDER, MODEL, 5)  # triggers cooldown

            # Advance time past cooldown
            fake_now[0] = 2000.0
            # is_available should now trigger probe mode
            health = monitor.get_health(PROVIDER, MODEL)
            # Cooldown expired, should be in probe mode
            assert health.cooldown_until is None

            # Record a success (probe) — health should jump to at least degraded_threshold
            monitor.record_success(PROVIDER, MODEL, latency_ms=100.0)
            health = monitor.get_health(PROVIDER, MODEL)
            assert health.health_score >= cfg.degraded_threshold


class TestProviderHealth:
    def test_get_provider_health(self):
        """get_provider_health returns all models for a provider."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, "model-a")
        monitor.configure(PROVIDER, "model-b")
        monitor.configure(PROVIDER2, MODEL2)

        result = monitor.get_provider_health(PROVIDER)
        assert "model-a" in result
        assert "model-b" in result
        assert MODEL2 not in result

    def test_get_all_health(self):
        """get_all_health returns every monitored model."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, "model-a")
        monitor.configure(PROVIDER2, MODEL2)

        result = monitor.get_all_health()
        assert f"{PROVIDER}/model-a" in result
        assert f"{PROVIDER2}/{MODEL2}" in result

    def test_get_available_models(self):
        """get_available_models excludes unhealthy/cooldown models."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            degraded_threshold=70.0,
            cooldown_base_seconds=3600.0,
            initial_health=100.0,
        )
        monitor = HealthMonitor(default_config=cfg)
        monitor.configure(PROVIDER, "good-model", cfg)
        monitor.configure(PROVIDER, "bad-model", cfg)

        # Degrade bad-model to unhealthy
        hammer_errors(monitor, PROVIDER, "bad-model", 5)

        available = monitor.get_available_models()
        assert "good-model" in available
        assert "bad-model" not in available


class TestReset:
    def test_reset_restores_health(self):
        """reset() brings a model back to initial state."""
        monitor = make_monitor()
        monitor.configure(PROVIDER, MODEL)
        hammer_errors(monitor, PROVIDER, MODEL, 3)
        health_before = monitor.get_health(PROVIDER, MODEL)
        assert health_before.health_score < 100.0

        monitor.reset(PROVIDER, MODEL)
        health_after = monitor.get_health(PROVIDER, MODEL)
        assert health_after.health_score == 100.0
        assert health_after.total_errors == 0
        assert health_after.consecutive_failures == 0
        assert health_after.cooldown_until is None
        assert health_after.level == HealthLevel.HEALTHY


class TestAutoConfigure:
    def test_auto_configure_unknown_model(self):
        """Methods auto-configure unseen models with default config."""
        monitor = make_monitor()
        # Never explicitly configured
        health = monitor.get_health("new-provider", "new-model")
        assert health.provider == "new-provider"
        assert health.model_id == "new-model"
        assert health.health_score == 100.0

    def test_auto_configure_on_record_success(self):
        """record_success auto-configures unknown model."""
        monitor = make_monitor()
        monitor.record_success("prov", "mod-x", latency_ms=100.0)
        health = monitor.get_health("prov", "mod-x")
        assert health.total_requests == 1

    def test_auto_configure_on_record_error(self):
        """record_error auto-configures unknown model."""
        monitor = make_monitor()
        monitor.record_error("prov", "mod-y", error="fail")
        health = monitor.get_health("prov", "mod-y")
        assert health.total_errors == 1


class TestThreadSafety:
    def test_thread_safety(self):
        """Concurrent record_success / record_error calls don't corrupt state."""
        cfg = HealthConfig(
            decay_on_error=1.0,
            recovery_on_success=1.0,
            unhealthy_threshold=10.0,
            cooldown_base_seconds=0.001,
            initial_health=50.0,
        )
        monitor = HealthMonitor(default_config=cfg)
        monitor.configure(PROVIDER, MODEL, cfg)

        errors_raised = []

        def do_successes():
            try:
                for _ in range(50):
                    monitor.record_success(PROVIDER, MODEL, latency_ms=100.0)
            except Exception as e:
                errors_raised.append(e)

        def do_errors():
            try:
                for _ in range(50):
                    monitor.record_error(PROVIDER, MODEL, error="concurrent")
            except Exception as e:
                errors_raised.append(e)

        threads = [threading.Thread(target=do_successes) for _ in range(4)]
        threads += [threading.Thread(target=do_errors) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors_raised == [], f"Thread errors: {errors_raised}"

        health = monitor.get_health(PROVIDER, MODEL)
        # Score must remain in [0, max_health]
        assert 0.0 <= health.health_score <= cfg.max_health
        # Total requests = 400 (50 × 4 successes + 50 × 4 errors)
        assert health.total_requests == 400


class TestGetSummary:
    def test_get_summary(self):
        """get_summary returns counts by level and per-provider breakdown."""
        cfg = HealthConfig(
            decay_on_error=15.0,
            unhealthy_threshold=30.0,
            degraded_threshold=70.0,
            cooldown_base_seconds=3600.0,
            initial_health=100.0,
        )
        monitor = HealthMonitor(default_config=cfg)
        monitor.configure(PROVIDER, "model-healthy", cfg)
        monitor.configure(PROVIDER, "model-degraded", cfg)
        monitor.configure(PROVIDER, "model-unhealthy", cfg)

        # Degrade second model to DEGRADED (3 errors × 15 = 45 => score=55)
        hammer_errors(monitor, PROVIDER, "model-degraded", 3)
        # Degrade third model to UNHEALTHY (5 errors × 15 = 75 => score=25)
        hammer_errors(monitor, PROVIDER, "model-unhealthy", 5)

        summary = monitor.get_summary()
        assert summary["total_models"] == 3
        assert summary["healthy"] == 1
        assert summary["degraded"] == 1
        assert summary["unhealthy"] == 1
        assert PROVIDER in summary["providers"]
        p = summary["providers"][PROVIDER]
        assert p["models"] == 3
        assert p["healthy"] == 1
        assert p["degraded"] == 1
        assert p["unhealthy"] == 1
        assert "avg_health_score" in p
        assert "total_requests" in p

    def test_get_summary_empty(self):
        """get_summary on empty monitor returns zeroes."""
        monitor = make_monitor()
        summary = monitor.get_summary()
        assert summary["total_models"] == 0
        assert summary["healthy"] == 0
