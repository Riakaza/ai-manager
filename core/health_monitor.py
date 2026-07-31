"""Health Monitor V15 — Multi-Provider Intelligence.

Tracks the health and reliability of each provider/model,
allowing the router to avoid unstable or failing providers.

Health score evolves over time:
- Successes slowly restore health (+recovery_on_success per call)
- Errors degrade health (-decay_on_error per error)
- Timeouts degrade more (-decay_on_timeout per timeout)
- When health drops below unhealthy_threshold, a cooldown is triggered
- Cooldown duration grows exponentially with consecutive failures
- After cooldown, partial recovery to degraded_threshold on success
"""

import logging
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger("orchestrator.health_monitor")


class HealthLevel(Enum):
    HEALTHY = "healthy"        # 70-100
    DEGRADED = "degraded"      # 30-70
    UNHEALTHY = "unhealthy"    # 0-30


@dataclass
class HealthConfig:
    """Configuration for health monitoring."""
    initial_health: float = 100.0
    decay_on_error: float = 15.0        # subtract on each error
    decay_on_timeout: float = 20.0      # subtract on timeout
    recovery_on_success: float = 5.0    # add on each success
    max_health: float = 100.0
    unhealthy_threshold: float = 30.0   # below this = avoid
    degraded_threshold: float = 70.0
    cooldown_base_seconds: float = 30.0  # base cooldown when unhealthy
    max_cooldown_seconds: float = 300.0
    window_size: int = 50               # track last N events


@dataclass
class ProviderHealth:
    """Current health state of a provider/model."""
    provider: str
    model_id: str
    health_score: float = 100.0
    level: HealthLevel = HealthLevel.HEALTHY
    availability: float = 1.0        # success_rate in window
    total_requests: int = 0
    total_errors: int = 0
    total_timeouts: int = 0
    consecutive_failures: int = 0
    average_latency_ms: float = 0.0
    last_success_at: Optional[float] = None
    last_error_at: Optional[float] = None
    last_error_message: str = ""
    cooldown_until: Optional[float] = None  # timestamp, None = no cooldown

    @property
    def is_available(self) -> bool:
        """True if not in cooldown and health > 0."""
        if self.cooldown_until and time.time() < self.cooldown_until:
            return False
        return self.health_score > 0


# Internal state for a tracked model (not exported as API surface)
@dataclass
class _ModelState:
    health: ProviderHealth
    config: HealthConfig
    # deque of (timestamp, success: bool, latency_ms: float)
    window: deque = field(default_factory=deque)
    # flag: we just came out of cooldown, next success triggers partial restore
    in_probe_mode: bool = False

    def __post_init__(self):
        self.window = deque(maxlen=self.config.window_size)


def _compute_level(score: float, config: HealthConfig) -> HealthLevel:
    if score >= config.degraded_threshold:
        return HealthLevel.HEALTHY
    if score >= config.unhealthy_threshold:
        return HealthLevel.DEGRADED
    return HealthLevel.UNHEALTHY


class HealthMonitor:
    """Monitors provider/model health and manages availability.

    Thread-safe. The Router queries this to exclude unstable providers.

    Usage:
        monitor = HealthMonitor()
        monitor.configure("gemini", "gemini-3.5-flash", HealthConfig())

        # After successful request:
        monitor.record_success("gemini", "gemini-3.5-flash", latency_ms=1200)

        # After failed request:
        monitor.record_error("gemini", "gemini-3.5-flash", error="timeout", is_timeout=True)

        # Router checks:
        health = monitor.get_health("gemini", "gemini-3.5-flash")
        if health.is_available and health.level != HealthLevel.UNHEALTHY:
            # use this model
    """

    def __init__(self, default_config: Optional[HealthConfig] = None):
        self._default_config = default_config or HealthConfig()
        self._states: dict[str, _ModelState] = {}
        self._lock = threading.Lock()

    # ─── Configuration ────────────────────────────────────────────────────

    def configure(self, provider: str, model_id: str, config: Optional[HealthConfig] = None) -> None:
        """Configure health monitoring for a specific model."""
        cfg = config or self._default_config
        key = self._key(provider, model_id)
        with self._lock:
            health = ProviderHealth(
                provider=provider,
                model_id=model_id,
                health_score=cfg.initial_health,
                level=_compute_level(cfg.initial_health, cfg),
            )
            self._states[key] = _ModelState(health=health, config=cfg)

    # ─── Recording events ─────────────────────────────────────────────────

    def record_success(self, provider: str, model_id: str, latency_ms: float = 0.0) -> None:
        """Record a successful request. Improves health score."""
        with self._lock:
            state = self._get_or_create(provider, model_id)
            h = state.health
            cfg = state.config
            now = time.time()

            # Update window
            state.window.append((now, True, latency_ms))

            # Counters
            h.total_requests += 1
            h.consecutive_failures = 0
            h.last_success_at = now

            # Probe mode: first success after cooldown → partial restore
            if state.in_probe_mode:
                h.health_score = max(h.health_score, cfg.degraded_threshold)
                state.in_probe_mode = False
                logger.info(
                    "[HealthMonitor] %s/%s: probe success — restored to degraded threshold (%.1f)",
                    provider, model_id, h.health_score,
                )
            else:
                h.health_score = min(cfg.max_health, h.health_score + cfg.recovery_on_success)

            # Recalculate derived fields
            self._recalculate(state)

    def record_error(self, provider: str, model_id: str, error: str = "", is_timeout: bool = False) -> None:
        """Record a failed request. Degrades health score."""
        with self._lock:
            state = self._get_or_create(provider, model_id)
            h = state.health
            cfg = state.config
            now = time.time()

            # Update window
            state.window.append((now, False, 0.0))

            # Counters
            h.total_requests += 1
            h.total_errors += 1
            if is_timeout:
                h.total_timeouts += 1
            h.consecutive_failures += 1
            h.last_error_at = now
            h.last_error_message = error

            # Degrade score
            decay = cfg.decay_on_timeout if is_timeout else cfg.decay_on_error
            h.health_score = max(0.0, h.health_score - decay)

            # Recalculate level and possibly trigger cooldown
            self._recalculate(state)

            if h.level == HealthLevel.UNHEALTHY and not (
                h.cooldown_until and time.time() < h.cooldown_until
            ):
                exponent = min(h.consecutive_failures - 1, 5)
                cooldown_duration = min(
                    cfg.cooldown_base_seconds * (2 ** exponent),
                    cfg.max_cooldown_seconds,
                )
                h.cooldown_until = now + cooldown_duration
                state.in_probe_mode = False  # will become True after cooldown expires on next check
                logger.warning(
                    "[HealthMonitor] %s/%s: UNHEALTHY (score=%.1f, failures=%d) — cooldown %.0fs until %.0f",
                    provider, model_id, h.health_score,
                    h.consecutive_failures, cooldown_duration, h.cooldown_until,
                )

    # ─── Querying ─────────────────────────────────────────────────────────

    def get_health(self, provider: str, model_id: str) -> ProviderHealth:
        """Get current health status for a model."""
        with self._lock:
            state = self._get_or_create(provider, model_id)
            self._maybe_exit_cooldown(state)
            # Return a snapshot copy
            import copy
            return copy.copy(state.health)

    def get_provider_health(self, provider: str) -> dict[str, ProviderHealth]:
        """Get health for all models of a provider."""
        with self._lock:
            result = {}
            for key, state in self._states.items():
                if state.health.provider == provider:
                    self._maybe_exit_cooldown(state)
                    import copy
                    result[state.health.model_id] = copy.copy(state.health)
            return result

    def get_all_health(self) -> dict[str, ProviderHealth]:
        """Get health for all monitored models."""
        with self._lock:
            result = {}
            for key, state in self._states.items():
                self._maybe_exit_cooldown(state)
                import copy
                result[key] = copy.copy(state.health)
            return result

    def get_available_models(self) -> list[str]:
        """Get list of model_ids that are currently available (not unhealthy/cooldown)."""
        with self._lock:
            available = []
            for key, state in self._states.items():
                self._maybe_exit_cooldown(state)
                h = state.health
                if h.is_available and h.level != HealthLevel.UNHEALTHY:
                    available.append(h.model_id)
            return available

    def is_model_available(self, provider: str, model_id: str) -> bool:
        """Quick check if model can be used."""
        with self._lock:
            state = self._get_or_create(provider, model_id)
            self._maybe_exit_cooldown(state)
            h = state.health
            return h.is_available and h.level != HealthLevel.UNHEALTHY

    def reset(self, provider: str, model_id: str) -> None:
        """Reset health to initial state."""
        with self._lock:
            state = self._get_or_create(provider, model_id)
            cfg = state.config
            h = state.health
            h.health_score = cfg.initial_health
            h.level = _compute_level(cfg.initial_health, cfg)
            h.availability = 1.0
            h.total_requests = 0
            h.total_errors = 0
            h.total_timeouts = 0
            h.consecutive_failures = 0
            h.average_latency_ms = 0.0
            h.last_success_at = None
            h.last_error_at = None
            h.last_error_message = ""
            h.cooldown_until = None
            state.window.clear()
            state.in_probe_mode = False

    def get_summary(self) -> dict:
        """Get summary metrics for all providers."""
        with self._lock:
            providers: dict[str, dict] = {}
            total_models = 0
            healthy_count = 0
            degraded_count = 0
            unhealthy_count = 0

            for key, state in self._states.items():
                self._maybe_exit_cooldown(state)
                h = state.health
                total_models += 1

                if h.level == HealthLevel.HEALTHY:
                    healthy_count += 1
                elif h.level == HealthLevel.DEGRADED:
                    degraded_count += 1
                else:
                    unhealthy_count += 1

                p = h.provider
                if p not in providers:
                    providers[p] = {
                        "models": 0,
                        "healthy": 0,
                        "degraded": 0,
                        "unhealthy": 0,
                        "avg_health_score": 0.0,
                        "total_requests": 0,
                        "total_errors": 0,
                    }
                providers[p]["models"] += 1
                providers[p]["total_requests"] += h.total_requests
                providers[p]["total_errors"] += h.total_errors
                providers[p]["avg_health_score"] += h.health_score

                if h.level == HealthLevel.HEALTHY:
                    providers[p]["healthy"] += 1
                elif h.level == HealthLevel.DEGRADED:
                    providers[p]["degraded"] += 1
                else:
                    providers[p]["unhealthy"] += 1

            # Finalize avg_health_score per provider
            for p_data in providers.values():
                n = p_data["models"]
                if n:
                    p_data["avg_health_score"] = round(p_data["avg_health_score"] / n, 1)

            return {
                "total_models": total_models,
                "healthy": healthy_count,
                "degraded": degraded_count,
                "unhealthy": unhealthy_count,
                "providers": providers,
            }

    # ─── Internal helpers ─────────────────────────────────────────────────

    @staticmethod
    def _key(provider: str, model_id: str) -> str:
        return f"{provider}/{model_id}"

    def _get_or_create(self, provider: str, model_id: str) -> _ModelState:
        """Return existing state or auto-configure with defaults (must be called under lock)."""
        key = self._key(provider, model_id)
        if key not in self._states:
            cfg = self._default_config
            health = ProviderHealth(
                provider=provider,
                model_id=model_id,
                health_score=cfg.initial_health,
                level=_compute_level(cfg.initial_health, cfg),
            )
            self._states[key] = _ModelState(health=health, config=cfg)
            logger.debug("[HealthMonitor] auto-configured %s/%s", provider, model_id)
        return self._states[key]

    def _recalculate(self, state: _ModelState) -> None:
        """Recalculate derived fields from window (must be called under lock)."""
        h = state.health
        cfg = state.config
        window = state.window

        # Level
        h.level = _compute_level(h.health_score, cfg)

        # Availability (success rate in window)
        if window:
            successes = sum(1 for _, ok, _ in window if ok)
            h.availability = successes / len(window)
        else:
            h.availability = 1.0

        # Average latency (only from successful calls with latency > 0)
        latencies = [lat for _, ok, lat in window if ok and lat > 0]
        h.average_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0

    def _maybe_exit_cooldown(self, state: _ModelState) -> None:
        """Check if cooldown has expired and enter probe mode (must be called under lock)."""
        h = state.health
        if h.cooldown_until and time.time() >= h.cooldown_until:
            # Cooldown expired — allow one probe request
            h.cooldown_until = None
            state.in_probe_mode = True
            logger.info(
                "[HealthMonitor] %s/%s: cooldown expired — entering probe mode",
                h.provider, h.model_id,
            )
