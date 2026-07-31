import time
import threading
import random
import logging
from dataclasses import dataclass
from collections import deque
from typing import Dict, Optional, Tuple, Any
from datetime import datetime

logger = logging.getLogger("orchestrator.rate_limiter")

@dataclass
class RateLimitConfig:
    rpm: int = 60
    tpm: int = 100000
    rpd: int = 1000
    cooldown_seconds: float = 1.0
    max_backoff_seconds: float = 60.0
    backoff_base: float = 2.0

@dataclass
class RateLimitStatus:
    is_allowed: bool
    wait_seconds: float
    rpm_remaining: int
    tpm_remaining: int
    rpd_remaining: int
    cooldown_until: Optional[float] = None

class RateLimiter:
    """Thread-safe rate limiter with sliding windows and exponential backoff.

    Usage:
        limiter = RateLimiter()
        limiter.configure("gemini", "gemini-3.5-flash", RateLimitConfig(rpm=20, rpd=20))

        status = limiter.check("gemini", "gemini-3.5-flash")
        if status.is_allowed:
            limiter.record_request("gemini", "gemini-3.5-flash", tokens_used=500)
        else:
            time.sleep(status.wait_seconds)
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._configs: Dict[str, RateLimitConfig] = {}
        self._provider_configs: Dict[str, RateLimitConfig] = {}
        self._rpm_windows: Dict[str, deque] = {}
        self._tpm_windows: Dict[str, deque] = {}
        self._rpd_counters: Dict[str, Tuple[str, int]] = {}
        self._failures: Dict[str, int] = {}
        self._cooldown_until: Dict[str, float] = {}

    def configure(self, provider: str, model_id: str, config: RateLimitConfig) -> None:
        """Configure rate limits for a specific model."""
        with self._lock:
            self._configs[f"{provider}:{model_id}"] = config
        logger.debug(f"Configured rate limits for {provider}:{model_id}: rpm={config.rpm}, tpm={config.tpm}, rpd={config.rpd}")

    def configure_provider(self, provider: str, config: RateLimitConfig) -> None:
        """Configure default rate limits for all models of a provider."""
        with self._lock:
            self._provider_configs[provider] = config
        logger.debug(f"Configured provider-level rate limits for {provider}: rpm={config.rpm}, tpm={config.tpm}, rpd={config.rpd}")

    def _get_config(self, provider: str, model_id: str) -> RateLimitConfig:
        """Get effective config for a model (model-level takes priority over provider-level)."""
        key = f"{provider}:{model_id}"
        return self._configs.get(key, self._provider_configs.get(provider, RateLimitConfig()))

    def _clean_windows(self, key: str, now: float) -> None:
        """Remove expired entries from sliding windows (must be called under lock)."""
        cutoff = now - 60.0
        if key in self._rpm_windows:
            while self._rpm_windows[key] and self._rpm_windows[key][0] < cutoff:
                self._rpm_windows[key].popleft()
        if key in self._tpm_windows:
            while self._tpm_windows[key] and self._tpm_windows[key][0][0] < cutoff:
                self._tpm_windows[key].popleft()

    def check(self, provider: str, model_id: str) -> RateLimitStatus:
        """Check if a request is allowed right now."""
        with self._lock:
            key = f"{provider}:{model_id}"
            now = time.time()
            config = self._get_config(provider, model_id)

            # Check cooldown/backoff first
            cooldown_expiry = self._cooldown_until.get(key, 0.0)
            if now < cooldown_expiry:
                wait = cooldown_expiry - now
                logger.warning(f"Request blocked for {key}: in backoff cooldown for {wait:.2f}s more")
                return RateLimitStatus(
                    is_allowed=False,
                    wait_seconds=wait,
                    rpm_remaining=0,
                    tpm_remaining=0,
                    rpd_remaining=0,
                    cooldown_until=cooldown_expiry,
                )

            # Clean expired entries
            self._clean_windows(key, now)

            # RPM check
            rpm_used = len(self._rpm_windows.get(key, deque()))
            rpm_remaining = config.rpm - rpm_used

            # TPM check
            tpm_used = sum(entry[1] for entry in self._tpm_windows.get(key, deque()))
            tpm_remaining = config.tpm - tpm_used

            # RPD check
            today = datetime.now().strftime("%Y-%m-%d")
            rpd_date, rpd_count = self._rpd_counters.get(key, (today, 0))
            current_rpd = rpd_count if rpd_date == today else 0
            rpd_remaining = config.rpd - current_rpd

            is_allowed = (rpm_remaining > 0) and (tpm_remaining > 0) and (rpd_remaining > 0)

            if not is_allowed:
                logger.warning(
                    f"Rate limit hit for {key}: rpm_remaining={rpm_remaining}, "
                    f"tpm_remaining={tpm_remaining}, rpd_remaining={rpd_remaining}"
                )

            logger.debug(
                f"Check {key}: allowed={is_allowed}, rpm={rpm_remaining}/{config.rpm}, "
                f"tpm={tpm_remaining}/{config.tpm}, rpd={rpd_remaining}/{config.rpd}"
            )

            return RateLimitStatus(
                is_allowed=is_allowed,
                wait_seconds=0.0,
                rpm_remaining=max(0, rpm_remaining),
                tpm_remaining=max(0, tpm_remaining),
                rpd_remaining=max(0, rpd_remaining),
                cooldown_until=None,
            )

    def record_request(self, provider: str, model_id: str, tokens_used: int = 0) -> None:
        """Record that a request was made (updates sliding windows and daily counter)."""
        with self._lock:
            key = f"{provider}:{model_id}"
            now = time.time()

            # Update RPM sliding window
            self._rpm_windows.setdefault(key, deque()).append(now)

            # Update TPM sliding window
            self._tpm_windows.setdefault(key, deque()).append((now, tokens_used))

            # Update RPD counter
            today = datetime.now().strftime("%Y-%m-%d")
            rpd_date, count = self._rpd_counters.get(key, (today, 0))
            if rpd_date == today:
                self._rpd_counters[key] = (today, count + 1)
            else:
                self._rpd_counters[key] = (today, 1)

            # Reset failure counter on successful request
            self._failures[key] = 0

            logger.debug(f"Recorded request for {key}: tokens={tokens_used}")

    def record_error(self, provider: str, model_id: str, is_rate_limit: bool = False) -> None:
        """Record an error. If is_rate_limit=True, trigger exponential backoff."""
        with self._lock:
            key = f"{provider}:{model_id}"
            if is_rate_limit:
                failures = self._failures.get(key, 0) + 1
                self._failures[key] = failures
                config = self._get_config(provider, model_id)
                jitter = random.uniform(0, 1)
                backoff = min(
                    config.max_backoff_seconds,
                    (config.backoff_base ** failures) + jitter
                )
                self._cooldown_until[key] = time.time() + backoff
                logger.error(
                    f"Rate limit error for {key} (failure #{failures}). "
                    f"Backing off for {backoff:.2f}s"
                )
            else:
                logger.debug(f"Non-rate-limit error recorded for {key}")

    def reset(self, provider: str, model_id: str) -> None:
        """Reset all counters and windows for a model."""
        with self._lock:
            key = f"{provider}:{model_id}"
            self._rpm_windows.pop(key, None)
            self._tpm_windows.pop(key, None)
            self._rpd_counters.pop(key, None)
            self._failures[key] = 0
            self._cooldown_until[key] = 0.0
        logger.debug(f"Reset all counters for {provider}:{model_id}")

    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics for all configured models."""
        with self._lock:
            now = time.time()
            metrics: Dict[str, Any] = {}
            all_keys = set(self._rpm_windows.keys()) | set(self._tpm_windows.keys())
            for key in all_keys:
                self._clean_windows(key, now)
                rpm_count = len(self._rpm_windows.get(key, deque()))
                tpm_count = sum(e[1] for e in self._tpm_windows.get(key, deque()))
                today = datetime.now().strftime("%Y-%m-%d")
                rpd_date, rpd_count = self._rpd_counters.get(key, (today, 0))
                current_rpd = rpd_count if rpd_date == today else 0
                failures = self._failures.get(key, 0)
                cooldown = self._cooldown_until.get(key, 0.0)
                metrics[key] = {
                    "rpm": rpm_count,
                    "tpm": tpm_count,
                    "rpd": current_rpd,
                    "failures": failures,
                    "cooldown_until": cooldown if cooldown > now else None,
                }
            return metrics

    def get_wait_time(self, provider: str, model_id: str) -> float:
        """Get time to wait before next request is allowed (0 if allowed now)."""
        return self.check(provider, model_id).wait_seconds
