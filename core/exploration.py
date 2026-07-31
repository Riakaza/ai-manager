import logging
import math
import random
import threading
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from enum import Enum

logger = logging.getLogger("orchestrator.exploration")


class ExplorationStrategy(Enum):
    EPSILON_GREEDY = "epsilon_greedy"
    UCB1 = "ucb1"
    THOMPSON_SAMPLING = "thompson_sampling"


@dataclass
class ExplorationConfig:
    """Configuration for exploration behavior."""
    strategy: ExplorationStrategy = ExplorationStrategy.UCB1
    exploration_ratio: float = 0.15       # 15% exploration for epsilon-greedy
    min_exploration_ratio: float = 0.05   # never go below 5%
    decay_rate: float = 0.995             # exploration decays as confidence grows
    ucb_confidence: float = 2.0           # c parameter in UCB1
    min_trials: int = 3                   # minimum trials before a model can be "best"
    cold_start_bonus: float = 10.0        # bonus score for untried models


@dataclass
class ArmStats:
    """Statistics for one arm (model) in the bandit."""
    model_id: str
    provider: str
    pulls: int = 0                    # times selected
    total_reward: float = 0.0         # sum of scores
    avg_reward: float = 0.0           # average score
    successes: int = 0                # for Thompson (alpha)
    failures: int = 0                 # for Thompson (beta)
    last_pulled: Optional[float] = None
    last_reward: float = 0.0

    @property
    def alpha(self) -> float:
        """Alpha for Beta distribution (Thompson)."""
        return self.successes + 1.0

    @property
    def beta(self) -> float:
        """Beta for Beta distribution (Thompson)."""
        return self.failures + 1.0


@dataclass
class ExplorationDecision:
    """Result of an exploration decision."""
    model_id: str
    provider: str
    is_exploration: bool
    strategy_used: ExplorationStrategy
    score: float              # UCB score or sampled value
    reason: str
    alternatives: List[str] = field(default_factory=list)  # other candidates considered


class ExplorationEngine:
    """Multi-Armed Bandit for model selection.

    Balances exploitation (use best known model) with exploration
    (try promising alternatives to discover better options).

    Usage:
        engine = ExplorationEngine(ExplorationConfig())
        engine.register_arm("gemini-3.5-flash", "gemini")
        engine.register_arm("llama-3.3-70b", "groq")

        decision = engine.select(category="code")
        # use decision.model_id ...
        # after getting result:
        engine.update("gemini-3.5-flash", reward=85.0, success=True)
    """

    def __init__(self, config: Optional[ExplorationConfig] = None):
        self.config = config or ExplorationConfig()
        self.arms: Dict[str, ArmStats] = {}
        self.total_pulls = 0
        self._lock = threading.Lock()

    def register_arm(self, model_id: str, provider: str) -> None:
        """Register a model as an arm in the bandit."""
        with self._lock:
            self.arms[model_id] = ArmStats(model_id=model_id, provider=provider)

    def select(self, category: str = "", exclude: Optional[List[str]] = None) -> ExplorationDecision:
        """Select a model using the configured strategy.

        Args:
            category: task category (for category-specific stats in future)
            exclude: model_ids to exclude (e.g., exhausted quota)
        """
        with self._lock:
            if not self.arms:
                raise ValueError("No arms registered")
            available = [a for m, a in self.arms.items() if exclude is None or m not in exclude]
            if not available:
                raise ValueError("No available arms after exclusion")

            if self.config.strategy == ExplorationStrategy.EPSILON_GREEDY:
                return self._select_epsilon_greedy(available)
            elif self.config.strategy == ExplorationStrategy.UCB1:
                return self._select_ucb1(available)
            return self._select_thompson(available)

    def update(self, model_id: str, reward: float, success: bool = True) -> None:
        """Update arm statistics after observing a reward.

        Args:
            model_id: which model was used
            reward: score obtained (0-100)
            success: whether the task succeeded
        """
        with self._lock:
            if model_id not in self.arms:
                return
            arm = self.arms[model_id]
            arm.pulls += 1
            arm.total_reward += reward
            arm.avg_reward = arm.total_reward / arm.pulls
            arm.last_reward = reward
            self.total_pulls += 1
            if success:
                arm.successes += 1
            else:
                arm.failures += 1

    def get_stats(self, model_id: str) -> Optional[ArmStats]:
        """Get statistics for a specific arm."""
        return self.arms.get(model_id)

    def get_all_stats(self) -> Dict[str, ArmStats]:
        """Get statistics for all arms."""
        return self.arms

    def get_exploration_rate(self) -> float:
        """Get current effective exploration rate (decays over time)."""
        rate = self.config.exploration_ratio * (self.config.decay_rate ** self.total_pulls)
        return max(self.config.min_exploration_ratio, rate)

    def get_ranking(self) -> List[Tuple[str, float]]:
        """Get arms sorted by average reward."""
        return sorted(
            [(m, a.avg_reward) for m, a in self.arms.items()],
            key=lambda x: x[1],
            reverse=True
        )

    def reset(self) -> None:
        """Reset all arm statistics."""
        with self._lock:
            for a in self.arms.values():
                a.pulls = 0
                a.total_reward = 0.0
                a.avg_reward = 0.0
                a.successes = 0
                a.failures = 0
                a.last_pulled = None
                a.last_reward = 0.0
            self.total_pulls = 0

    # Internal methods

    def _select_epsilon_greedy(self, arms: List[ArmStats]) -> ExplorationDecision:
        """Epsilon-greedy selection: explore with probability epsilon, exploit otherwise."""
        rate = self.get_exploration_rate()
        alternatives = [a.model_id for a in arms]

        if random.random() < rate:
            choice = random.choice(arms)
            return ExplorationDecision(
                model_id=choice.model_id,
                provider=choice.provider,
                is_exploration=True,
                strategy_used=ExplorationStrategy.EPSILON_GREEDY,
                score=0.0,
                reason="random exploration",
                alternatives=[a for a in alternatives if a != choice.model_id]
            )

        # Exploit: pick arm with highest adjusted avg_reward (cold start bonus for untried)
        best = max(
            arms,
            key=lambda a: a.avg_reward + (self.config.cold_start_bonus if a.pulls < self.config.min_trials else 0)
        )
        return ExplorationDecision(
            model_id=best.model_id,
            provider=best.provider,
            is_exploration=False,
            strategy_used=ExplorationStrategy.EPSILON_GREEDY,
            score=best.avg_reward,
            reason="exploitation",
            alternatives=[a for a in alternatives if a != best.model_id]
        )

    def _select_ucb1(self, arms: List[ArmStats]) -> ExplorationDecision:
        """UCB1 selection: score = avg_reward + c * sqrt(ln(N) / n_i)."""
        total = max(1, sum(a.pulls for a in arms))
        scores: Dict[str, float] = {}

        for a in arms:
            if a.pulls == 0:
                scores[a.model_id] = float('inf')
            else:
                scores[a.model_id] = (
                    a.avg_reward
                    + self.config.ucb_confidence * math.sqrt(math.log(total) / a.pulls)
                )

        best_id = max(scores, key=scores.get)
        best_arm = self.arms[best_id]
        ucb_score = scores[best_id]

        # If UCB score significantly exceeds avg_reward, it's driven by exploration bonus
        is_exploration = ucb_score > best_arm.avg_reward

        alternatives = [m for m in scores if m != best_id]
        return ExplorationDecision(
            model_id=best_id,
            provider=best_arm.provider,
            is_exploration=is_exploration,
            strategy_used=ExplorationStrategy.UCB1,
            score=ucb_score,
            reason="ucb selection",
            alternatives=alternatives
        )

    def _select_thompson(self, arms: List[ArmStats]) -> ExplorationDecision:
        """Thompson sampling: sample from Beta(alpha, beta) for each arm."""
        samples: Dict[str, float] = {
            a.model_id: random.betavariate(a.alpha, a.beta)
            for a in arms
        }
        best_id = max(samples, key=samples.get)
        best_arm = self.arms[best_id]

        alternatives = [m for m in samples if m != best_id]
        return ExplorationDecision(
            model_id=best_id,
            provider=best_arm.provider,
            is_exploration=False,
            strategy_used=ExplorationStrategy.THOMPSON_SAMPLING,
            score=samples[best_id],
            reason="thompson sample",
            alternatives=alternatives
        )
