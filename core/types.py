"""Types fondamentaux du systeme d'orchestration."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time


class TaskTier(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class OrchestrationMode(Enum):
    SEQUENTIAL = "sequential"
    DEBATE = "debate"
    SPECIALIZATION = "specialization"
    FALLBACK = "fallback"


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    RETRYING = "retrying"


@dataclass
class ModelInfo:
    id: str
    provider: str
    tier: TaskTier
    rpm: int = 0
    rpd: int = 0
    description: str = ""


@dataclass
class TaskRequest:
    prompt: str
    context: str = ""
    tier: Optional[TaskTier] = None
    preferred_provider: Optional[str] = None
    preferred_model: Optional[str] = None
    mode: OrchestrationMode = OrchestrationMode.SEQUENTIAL
    max_retries: int = 3
    metadata: dict = field(default_factory=dict)


@dataclass
class ModelResponse:
    content: str
    model_id: str
    provider: str
    duration_ms: float = 0
    tokens_used: int = 0
    attempt: int = 1
    is_fallback: bool = False


@dataclass
class ValidationResult:
    is_valid: bool
    score: float = 0.0
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)


@dataclass
class TaskResult:
    status: TaskStatus
    response: Optional[ModelResponse] = None
    validation: Optional[ValidationResult] = None
    total_attempts: int = 0
    total_duration_ms: float = 0
    history: list = field(default_factory=list)
    mode_used: OrchestrationMode = OrchestrationMode.SEQUENTIAL
    execution_report: Optional[object] = None


@dataclass
class MetricEntry:
    timestamp: float = field(default_factory=time.time)
    provider: str = ""
    model_id: str = ""
    task_tier: str = ""
    mode: str = ""
    duration_ms: float = 0
    attempts: int = 0
    status: str = ""
    tokens_used: int = 0
    is_fallback: bool = False
