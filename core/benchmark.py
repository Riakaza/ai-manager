"""Benchmark Engine V8 — comparaison automatique des modeles sur une meme tache.

Responsabilite unique: executer une tache identique sur N modeles,
scorer chaque resultat de maniere identique, et produire un classement.

Le benchmark peut fonctionner:
- en sequentiel (un modele apres l'autre)
- en parallele (via threading)

Il ne prend aucune decision. Il produit des donnees comparatives.
"""

import time
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.types import ModelInfo, ModelResponse
from core.scorer import Scorer, ScoreResult
from core.judge import Judge, Judgment
from core.blocking import BlockingDetector, BlockingAnalysis

logger = logging.getLogger("orchestrator.benchmark")


@dataclass
class BenchmarkEntry:
    """Resultat d'un modele sur une tache benchmark."""
    model_id: str
    provider: str
    content: str
    score: float
    judgment: Optional[Judgment] = None
    blocking: Optional[BlockingAnalysis] = None
    duration_ms: float = 0.0
    error: str = ""
    rank: int = 0


@dataclass
class BenchmarkResult:
    """Resultat complet d'un benchmark."""
    task: str
    entries: list[BenchmarkEntry] = field(default_factory=list)
    ranking: list[str] = field(default_factory=list)
    winner: str = ""
    total_duration_ms: float = 0.0
    mode: str = "sequential"
    scoring_profile: str = "default"

    @property
    def summary(self) -> dict:
        return {
            "task": self.task[:80],
            "winner": self.winner,
            "mode": self.mode,
            "models_tested": len(self.entries),
            "ranking": self.ranking,
            "scores": {e.model_id: e.score for e in self.entries},
            "durations": {e.model_id: e.duration_ms for e in self.entries},
            "total_duration_ms": self.total_duration_ms,
        }


class BenchmarkEngine:
    """Execute des benchmarks comparatifs entre modeles.

    Usage:
        engine = BenchmarkEngine(scorer, judge, blocker)
        result = engine.run(
            task="Cree une API FastAPI CRUD",
            models=[model_a, model_b, model_c],
            generate_fn=provider.generate,
            mode="parallel",
        )
        print(result.ranking)  # ['gemini-3.5-flash', 'qwen-plus', ...]
    """

    def __init__(
        self,
        scorer: Scorer,
        judge: Optional[Judge] = None,
        blocking_detector: Optional[BlockingDetector] = None,
        max_workers: int = 4,
    ):
        self._scorer = scorer
        self._judge = judge or Judge()
        self._blocking = blocking_detector or BlockingDetector()
        self._max_workers = max_workers

    def run(
        self,
        task: str,
        models: list[ModelInfo],
        generate_fn: Callable[[str, ModelInfo], ModelResponse],
        context: str = "",
        mode: str = "sequential",
        scoring_profile: str = "default",
        criteria: list[str] = None,
    ) -> BenchmarkResult:
        """Execute le benchmark sur tous les modeles."""
        start_time = time.time()

        logger.info(
            "\n[BENCHMARK] Starting\n"
            "  Task: %s\n"
            "  Models: %s\n"
            "  Mode: %s",
            task[:60],
            [m.id for m in models],
            mode,
        )

        if mode == "parallel":
            entries = self._run_parallel(task, models, generate_fn, context, scoring_profile, criteria)
        else:
            entries = self._run_sequential(task, models, generate_fn, context, scoring_profile, criteria)

        # Classer les resultats
        valid_entries = [e for e in entries if not e.error]
        valid_entries.sort(key=lambda e: e.score, reverse=True)

        for rank, entry in enumerate(valid_entries, 1):
            entry.rank = rank

        ranking = [e.model_id for e in valid_entries]
        winner = ranking[0] if ranking else ""

        total_duration = (time.time() - start_time) * 1000

        logger.info(
            "\n[BENCHMARK] Complete\n"
            "  Winner: %s\n"
            "  Ranking: %s\n"
            "  Duration: %.0fms",
            winner, ranking, total_duration,
        )

        return BenchmarkResult(
            task=task,
            entries=entries,
            ranking=ranking,
            winner=winner,
            total_duration_ms=total_duration,
            mode=mode,
            scoring_profile=scoring_profile,
        )

    def _run_sequential(
        self, task: str, models: list[ModelInfo],
        generate_fn: Callable, context: str,
        scoring_profile: str, criteria: Optional[list[str]],
    ) -> list[BenchmarkEntry]:
        """Execute les modeles un par un."""
        entries = []
        for model in models:
            entry = self._evaluate_model(task, model, generate_fn, context, scoring_profile, criteria)
            entries.append(entry)
        return entries

    def _run_parallel(
        self, task: str, models: list[ModelInfo],
        generate_fn: Callable, context: str,
        scoring_profile: str, criteria: Optional[list[str]],
    ) -> list[BenchmarkEntry]:
        """Execute les modeles en parallele."""
        entries = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(
                    self._evaluate_model, task, model, generate_fn, context, scoring_profile, criteria
                ): model
                for model in models
            }
            for future in as_completed(futures):
                try:
                    entry = future.result()
                    entries.append(entry)
                except Exception as e:
                    model = futures[future]
                    entries.append(BenchmarkEntry(
                        model_id=model.id,
                        provider=model.provider,
                        content="",
                        score=0.0,
                        error=str(e),
                    ))
        return entries

    def _evaluate_model(
        self, task: str, model: ModelInfo,
        generate_fn: Callable, context: str,
        scoring_profile: str, criteria: Optional[list[str]],
    ) -> BenchmarkEntry:
        """Genere et evalue une reponse pour un modele."""
        start = time.time()

        try:
            response = generate_fn(task, model)
            content = response.content
        except Exception as e:
            duration = (time.time() - start) * 1000
            logger.warning("[BENCHMARK] Error for %s: %s", model.id, e)
            return BenchmarkEntry(
                model_id=model.id,
                provider=model.provider,
                content="",
                score=0.0,
                duration_ms=duration,
                error=str(e),
            )

        duration = (time.time() - start) * 1000

        # Scoring
        score_result = self._scorer.score(content, task, context, profile=scoring_profile)

        # Judge evaluation
        judgment = self._judge.evaluate(task, content, criteria or [])

        # Blocking analysis
        blocking = self._blocking.analyze(content, task)

        # Score final: combine scorer + judge, penalise par blockers
        final_score = (score_result.total * 0.6 + judgment.overall_score * 0.4)
        if blocking.critical_count > 0:
            final_score *= 0.3
        elif blocking.high_count > 0:
            final_score *= 0.7

        logger.info(
            "[BENCHMARK] %s: score=%.1f judge=%.1f blocking=%d duration=%.0fms",
            model.id, score_result.total, judgment.overall_score,
            blocking.critical_count + blocking.high_count, duration,
        )

        return BenchmarkEntry(
            model_id=model.id,
            provider=model.provider,
            content=content,
            score=round(final_score, 1),
            judgment=judgment,
            blocking=blocking,
            duration_ms=duration,
        )

    def compare(self, result: BenchmarkResult) -> dict:
        """Produit une comparaison detaillee entre les modeles."""
        if not result.entries:
            return {}

        comparison = {
            "winner": result.winner,
            "models": {},
        }

        for entry in result.entries:
            model_data = {
                "rank": entry.rank,
                "score": entry.score,
                "duration_ms": entry.duration_ms,
                "error": entry.error,
            }
            if entry.judgment:
                model_data["strengths"] = entry.judgment.strengths
                model_data["weaknesses"] = entry.judgment.weaknesses
                model_data["problems"] = entry.judgment.problems
            if entry.blocking:
                model_data["security_issues"] = entry.blocking.critical_count + entry.blocking.high_count

            comparison["models"][entry.model_id] = model_data

        return comparison
