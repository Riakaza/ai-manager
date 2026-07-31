"""
Tests for core.rate_limiter (V15 Rate Limiter)
At least 21 tests covering all major behaviors.
"""
import pytest
import time
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

from core.rate_limiter import RateLimiter, RateLimitConfig, RateLimitStatus


@pytest.fixture
def limiter():
    return RateLimiter()


# ---------------------------------------------------------------------------
# Basic initialization & configuration
# ---------------------------------------------------------------------------

def test_init_empty(limiter):
    """A fresh limiter has no configured models and empty metrics."""
    assert isinstance(limiter, RateLimiter)
    assert limiter.get_metrics() == {}


def test_configure_model(limiter):
    """configure() stores model-level limits and they're visible via check()."""
    limiter.configure("p", "m", RateLimitConfig(rpm=10))
    status = limiter.check("p", "m")
    assert status.rpm_remaining == 10


def test_configure_provider(limiter):
    """configure_provider() acts as a default for any model under that provider."""
    limiter.configure_provider("p", RateLimitConfig(rpm=5))
    status = limiter.check("p", "any_model")
    assert status.rpm_remaining == 5


# ---------------------------------------------------------------------------
# check() – allowed / denied states
# ---------------------------------------------------------------------------

def test_check_allowed_initially(limiter):
    """A brand-new key should always be allowed."""
    assert limiter.check("p", "m").is_allowed is True


def test_check_rpm_exceeded(limiter):
    """Recording rpm requests equal to the limit should block the next one."""
    limiter.configure("p", "m", RateLimitConfig(rpm=1))
    limiter.record_request("p", "m")
    assert limiter.check("p", "m").is_allowed is False


def test_check_tpm_exceeded(limiter):
    """Recording tokens above the TPM limit should block the next request."""
    limiter.configure("p", "m", RateLimitConfig(tpm=100))
    limiter.record_request("p", "m", tokens_used=150)
    assert limiter.check("p", "m").is_allowed is False


def test_check_rpd_exceeded(limiter):
    """Recording a request equal to RPD limit should block subsequent ones."""
    limiter.configure("p", "m", RateLimitConfig(rpd=1))
    limiter.record_request("p", "m")
    assert limiter.check("p", "m").is_allowed is False


# ---------------------------------------------------------------------------
# record_request() – window updates
# ---------------------------------------------------------------------------

def test_record_request_updates_windows(limiter):
    """After one record_request, rpm_remaining should drop by 1."""
    limiter.record_request("p", "m")
    status = limiter.check("p", "m")
    assert status.rpm_remaining == 59  # default rpm=60


def test_record_request_with_tokens(limiter):
    """Tokens are tracked in the TPM sliding window."""
    limiter.record_request("p", "m", tokens_used=500)
    status = limiter.check("p", "m")
    assert status.tpm_remaining == 99_500  # default tpm=100_000


# ---------------------------------------------------------------------------
# Sliding-window expiry (mocked time)
# ---------------------------------------------------------------------------

def test_sliding_window_expires(limiter):
    """Requests older than 60 s should fall out of the sliding window."""
    with patch("core.rate_limiter.time") as mock_time:
        mock_time.time.return_value = 1000.0
        limiter.configure("p", "m", RateLimitConfig(rpm=1))
        limiter.record_request("p", "m")

        # Advance time past the 60-second window
        mock_time.time.return_value = 1061.0
        assert limiter.check("p", "m").is_allowed is True


# ---------------------------------------------------------------------------
# record_error() – backoff behaviour
# ---------------------------------------------------------------------------

def test_record_error_no_backoff(limiter):
    """A non-rate-limit error should NOT trigger cooldown."""
    limiter.record_error("p", "m", is_rate_limit=False)
    assert limiter.check("p", "m").is_allowed is True


def test_record_error_rate_limit_backoff(limiter):
    """A rate-limit error MUST block the model until backoff expires."""
    limiter.record_error("p", "m", is_rate_limit=True)
    status = limiter.check("p", "m")
    assert status.is_allowed is False
    assert status.wait_seconds > 0


def test_backoff_exponential(limiter):
    """Each successive rate-limit error should increase the wait time."""
    limiter.configure("p", "m", RateLimitConfig(backoff_base=2.0, max_backoff_seconds=3600.0))
    with patch("core.rate_limiter.time") as mock_time:
        mock_time.time.return_value = 1000.0

        # First error: backoff ≈ 2^1 + jitter ~ 2-3 s
        limiter.record_error("p", "m", is_rate_limit=True)
        wait1 = limiter.check("p", "m").wait_seconds

        # Second error: backoff ≈ 2^2 + jitter ~ 4-5 s
        limiter.record_error("p", "m", is_rate_limit=True)
        wait2 = limiter.check("p", "m").wait_seconds

        assert wait2 > wait1


def test_backoff_max_cap(limiter):
    """Backoff must never exceed max_backoff_seconds."""
    limiter.configure("p", "m", RateLimitConfig(max_backoff_seconds=1.0, backoff_base=2.0))
    for _ in range(20):
        limiter.record_error("p", "m", is_rate_limit=True)
    # After many failures, the cooldown_until is in the future, but the cap
    # on a single backoff computation was at most 1.0 s per step.
    # The wait_seconds returned should be <= max_backoff_seconds.
    wait = limiter.check("p", "m").wait_seconds
    assert wait <= 1.0


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------

def test_reset_clears_everything(limiter):
    """After reset, the model should behave as if freshly configured."""
    limiter.configure("p", "m", RateLimitConfig(rpm=1))
    limiter.record_request("p", "m")
    limiter.record_error("p", "m", is_rate_limit=True)
    limiter.reset("p", "m")

    status = limiter.check("p", "m")
    assert status.is_allowed is True
    assert status.rpm_remaining == 1  # config is preserved, but window is empty


# ---------------------------------------------------------------------------
# get_metrics()
# ---------------------------------------------------------------------------

def test_get_metrics_empty(limiter):
    """With no requests recorded, metrics should be empty."""
    assert limiter.get_metrics() == {}


def test_get_metrics_with_data(limiter):
    """After a request, the model's key should appear in metrics."""
    limiter.record_request("p", "m")
    metrics = limiter.get_metrics()
    assert "p:m" in metrics
    assert metrics["p:m"]["rpm"] == 1


# ---------------------------------------------------------------------------
# get_wait_time()
# ---------------------------------------------------------------------------

def test_get_wait_time_zero_when_allowed(limiter):
    """No wait needed when the model is under limits."""
    assert limiter.get_wait_time("p", "m") == 0.0


def test_get_wait_time_positive_when_limited(limiter):
    """After a rate-limit error, wait time should be positive."""
    limiter.record_error("p", "m", is_rate_limit=True)
    assert limiter.get_wait_time("p", "m") > 0


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

def test_thread_safety(limiter):
    """Concurrent record_request calls should not corrupt internal state."""
    def worker():
        for _ in range(10):
            limiter.record_request("p", "m")

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(worker) for _ in range(5)]
        for f in futures:
            f.result()

    # 5 workers × 10 requests = 50, which is within the default RPM of 60
    status = limiter.check("p", "m")
    assert status.rpm_remaining == 10  # 60 - 50


# ---------------------------------------------------------------------------
# Multiple independent models
# ---------------------------------------------------------------------------

def test_multiple_models_independent(limiter):
    """Exhausting one model's quota must not affect a different model."""
    limiter.configure("p", "m1", RateLimitConfig(rpm=1))
    limiter.configure("p", "m2", RateLimitConfig(rpm=10))
    limiter.record_request("p", "m1")

    assert limiter.check("p", "m1").is_allowed is False
    assert limiter.check("p", "m2").is_allowed is True
