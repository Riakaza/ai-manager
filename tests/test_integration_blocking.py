"""Tests de non-regression: le Blocking Detector doit TOUJOURS avoir le dernier mot.

Ce fichier valide que peu importe le score, le mode, ou le modele,
un secret hardcode est TOUJOURS rejete.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import MagicMock, patch

from core.orchestrator import Orchestrator
from core.config import Config
from core.types import TaskRequest, OrchestrationMode, TaskStatus, ModelResponse
from core.blocking import BlockingDetector
from core.decision import DecisionEngine, Decision
from core.scorer import Scorer
from core.critique_loop import CritiqueLoop
from core.supervisor import Supervisor
from core.prompt_builder import PromptBuilder


# Le code exact qui a cause le bug
BUG_CODE = '''from fastapi import FastAPI
import jwt

app = FastAPI()
SECRET_KEY = "SUPER_SECRET_KEY_FOR_DEVELOPMENT"

@app.post("/login")
def login(username: str, password: str):
    token = jwt.encode({"sub": username}, SECRET_KEY, algorithm="HS256")
    return {"access_token": token}

@app.get("/protected")
def protected():
    return {"message": "ok"}
'''

# Le code corrige (doit etre accepte)
FIXED_CODE = '''import os
from fastapi import FastAPI
import jwt

app = FastAPI()
SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY must be set")

@app.post("/login")
def login(username: str, password: str):
    token = jwt.encode({"sub": username}, SECRET_KEY, algorithm="HS256")
    return {"access_token": token}

@app.get("/protected")
def protected():
    return {"message": "ok"}
'''


class TestNonRegressionBlocking:
    """Tests permanents: un secret hardcode ne doit JAMAIS etre accepte."""

    def test_exact_bug_case_is_blocked(self):
        """Le cas exact rapporte doit etre bloque."""
        detector = BlockingDetector()
        result = detector.analyze(BUG_CODE)
        assert result.has_blockers, "BUG: SECRET_KEY hardcodee n'est pas detectee"
        assert result.critical_count >= 1

    def test_exact_bug_case_decision_is_reject(self):
        """Le Decision Engine doit rejeter meme avec score eleve."""
        scorer = Scorer()
        detector = BlockingDetector()
        engine = DecisionEngine()

        score = scorer.score(BUG_CODE, "API JWT", profile="security_critical")
        blocking = detector.analyze(BUG_CODE, "API JWT")
        decision = engine.decide(score, blocking, min_score=75, iteration=1, max_iterations=3)

        assert decision.decision != Decision.ACCEPT, \
            f"BUG: score={score.total} avec secret hardcode devrait etre REJECT, got {decision.decision.value}"
        assert decision.confidence.value == "low"

    def test_fixed_code_is_accepted(self):
        """Le code corrige doit passer."""
        scorer = Scorer()
        detector = BlockingDetector()
        engine = DecisionEngine()

        score = scorer.score(FIXED_CODE, "API JWT", profile="security_critical")
        blocking = detector.analyze(FIXED_CODE, "API JWT")
        decision = engine.decide(score, blocking, min_score=75, iteration=1, max_iterations=3)

        assert decision.decision == Decision.ACCEPT

    def test_blocking_executed_in_critique_loop(self):
        """La critique loop doit TOUJOURS executer le blocking check."""
        loop = CritiqueLoop(
            Scorer(), Supervisor(), PromptBuilder(),
            BlockingDetector(), DecisionEngine(),
        )
        from core.types import ModelInfo, TaskTier
        from core.supervisor import TaskAnalysis, TaskDifficulty, TaskCategory

        model = ModelInfo(id="test", provider="test", tier=TaskTier.MEDIUM)
        analysis = TaskAnalysis(
            difficulty=TaskDifficulty.MODERATE,
            category=TaskCategory.SECURITY,
            recommended_mode=OrchestrationMode.SEQUENTIAL,
            recommended_tier=TaskTier.MEDIUM,
            success_criteria=[],
            estimated_iterations=2,
            min_score=75,
            reasoning="test",
            scoring_profile="security_critical",
        )

        def gen(prompt, m):
            return ModelResponse(content=BUG_CODE, model_id=m.id, provider=m.provider)

        result = loop.run("API JWT", "", analysis, gen, model)

        # Verifier que blocking_executed=True pour chaque iteration
        for iteration in result.iterations:
            assert iteration.blocking_executed, \
                f"BUG: blocking non execute a l'iteration {iteration.iteration}"

        # Verifier que le code avec secret est rejete
        assert not result.accepted or result.final_score < 75, \
            "BUG: code avec secret hardcode accepte par la critique loop"

    def test_orchestrator_rejects_with_mocked_provider(self):
        """Test end-to-end: l'orchestrateur complet rejette le secret."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            config = Config()
            orch = Orchestrator(config)

            mock_provider = MagicMock()
            mock_provider.name = "gemini"
            mock_provider.generate.return_value = ModelResponse(
                content=BUG_CODE,
                model_id="gemini-3.1-flash-lite",
                provider="gemini",
                duration_ms=100,
            )
            orch._providers["gemini"] = mock_provider

            request = TaskRequest(
                prompt="Cree une API FastAPI avec authentification JWT",
                mode=OrchestrationMode.SEQUENTIAL,
            )
            result = orch.run(request)

            # Le resultat ne doit PAS etre accepte
            # (il sera marque failed OU le contenu contiendra des blockers dans l'historique)
            has_blocking = any(
                h.get("blocking_issues", []) for h in result.history
            )
            assert has_blocking, "BUG: aucun blocker detecte dans le pipeline complet"

            # Verifier que blocking_executed est toujours True
            for h in result.history:
                if h.get("decision") != "error":
                    assert h.get("blocking_executed", False), \
                        f"BUG: blocking non execute a l'iteration {h.get('iteration')}"


class TestBlockingAllModes:
    """Verifier que le blocking fonctionne quel que soit le mode."""

    def _run_with_mode(self, mode: OrchestrationMode) -> dict:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            config = Config()
            orch = Orchestrator(config)

            mock_provider = MagicMock()
            mock_provider.name = "gemini"
            mock_provider.generate.return_value = ModelResponse(
                content=BUG_CODE,
                model_id="gemini-3.1-flash-lite",
                provider="gemini",
                duration_ms=100,
            )
            orch._providers["gemini"] = mock_provider

            request = TaskRequest(
                prompt="Cree une API FastAPI avec authentification JWT",
                mode=mode,
            )
            return orch.run(request)

    def test_sequential_blocks(self):
        result = self._run_with_mode(OrchestrationMode.SEQUENTIAL)
        has_blocking = any(h.get("blocking_issues", []) for h in result.history)
        assert has_blocking

    def test_debate_blocks(self):
        result = self._run_with_mode(OrchestrationMode.DEBATE)
        has_blocking = any(h.get("blocking_issues", []) for h in result.history)
        assert has_blocking

    def test_fallback_blocks(self):
        result = self._run_with_mode(OrchestrationMode.FALLBACK)
        has_blocking = any(h.get("blocking_issues", []) for h in result.history)
        assert has_blocking

    def test_specialization_blocks(self):
        result = self._run_with_mode(OrchestrationMode.SPECIALIZATION)
        has_blocking = any(h.get("blocking_issues", []) for h in result.history)
        assert has_blocking


class TestBlockingVariants:
    """Toutes les variantes de secrets doivent etre detectees."""

    @pytest.fixture
    def detector(self):
        return BlockingDetector()

    @pytest.mark.parametrize("code,should_block", [
        ('SECRET_KEY = "SUPER_SECRET_KEY_FOR_DEVELOPMENT"', True),
        ('SECRET_KEY = "secret"', True),
        ('JWT_SECRET = "abc123"', True),
        ('API_KEY = "my-key"', True),
        ('JWT_SECRET="value"', True),
        ('self.secret_key = "mysecret"', True),
        ('config["SECRET_KEY"] = "hardcoded"', True),
        ('app.config["SECRET_KEY"] = "val"', True),
        ('DATABASE_PASSWORD = "admin123"', True),
        ('TOKEN_SECRET = "tok"', True),
        ('password = "pass123"', True),
        ('SECRET_KEY = os.getenv("SECRET_KEY")', False),
        ('SECRET_KEY = os.environ["SECRET_KEY"]', False),
        ('SECRET_KEY = settings.SECRET_KEY', False),
        ('SECRET_KEY = None', False),
        ('SECRET_KEY = ""', False),
        ('# SECRET_KEY = "commented"', False),
    ])
    def test_secret_variant(self, detector, code, should_block):
        result = detector.analyze(code)
        if should_block:
            assert result.has_blockers, f"Expected BLOCK for: {code}"
        else:
            secret_issues = [i for i in result.issues if "secret" in i.message.lower() or "SECRET" in i.message]
            assert len(secret_issues) == 0, f"Expected PASS for: {code}, got: {[i.message for i in result.issues]}"
