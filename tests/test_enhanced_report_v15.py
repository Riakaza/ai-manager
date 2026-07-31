"""Tests for EnhancedReportBuilder V15."""

import json
import pytest
from core.enhanced_report import EnhancedExecutionReport, EnhancedReportBuilder
from core.judge_v2 import JudgeV2, JudgeV2Verdict


# ─── Fixtures ────────────────────────────────────────────────────────────────

def make_verdict(score: float = 82.3) -> JudgeV2Verdict:
    """Return a minimal JudgeV2Verdict for testing."""
    return JudgeV2Verdict(
        overall_score=score,
        verdict="accept",
        confidence="high",
        architecture_score=85.0,
        security_score=95.0,
        maintainability_score=80.0,
        readability_score=78.0,
        performance_score=82.0,
        strengths=["Good architecture"],
        weaknesses=[],
        risks=[],
    )


def make_full_builder() -> EnhancedReportBuilder:
    """Return a builder with all fields set."""
    builder = EnhancedReportBuilder()
    builder.set_task("task-123", "code_generation", "moderate", "high")
    builder.set_model_selection(
        "gemini-3.5-flash", "gemini", "Best for code", "adaptive_scoring",
        alternatives=["llama-3.3-70b", "qwen-plus"],
    )
    builder.set_execution(score=85.0, time_ms=3200, iterations=1, tokens=1200, cost=0.001)
    builder.set_judge_verdict(make_verdict())
    builder.set_provider_health("healthy", 95.0)
    builder.set_ranking_info(rank=1, impact=0.5, leader="gemini-3.5-flash")
    return builder


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestEnhancedReportBuilderInit:

    def test_builder_init(self):
        builder = EnhancedReportBuilder()
        assert isinstance(builder._report, EnhancedExecutionReport)
        assert builder._report.task_id == ""
        assert builder._report.chosen_model == ""
        assert builder._report.score == 0.0


class TestSetTask:

    def test_set_task(self):
        builder = EnhancedReportBuilder()
        result = builder.set_task("task-abc", "code_generation", "complex", "high")
        assert result is builder  # fluent
        assert builder._report.task_id == "task-abc"
        assert builder._report.category == "code_generation"
        assert builder._report.complexity == "complex"
        assert builder._report.difficulty == "high"


class TestSetModelSelection:

    def test_set_model_selection(self):
        builder = EnhancedReportBuilder()
        builder.set_model_selection(
            "gemini-3.5-flash", "gemini", "Best for code", "adaptive_scoring",
            alternatives=["llama-3.3-70b"],
        )
        assert builder._report.chosen_model == "gemini-3.5-flash"
        assert builder._report.chosen_provider == "gemini"
        assert builder._report.selection_reason == "Best for code"
        assert builder._report.selection_method == "adaptive_scoring"
        assert "llama-3.3-70b" in builder._report.alternatives

    def test_set_model_selection_exploration(self):
        builder = EnhancedReportBuilder()
        builder.set_model_selection(
            "qwen-plus", "qwen", "Exploration trial", "exploration",
            is_exploration=True, exploration_reason="Testing new model",
        )
        assert builder._report.is_exploration is True
        assert builder._report.exploration_reason == "Testing new model"

    def test_set_model_selection_no_alternatives(self):
        builder = EnhancedReportBuilder()
        builder.set_model_selection("model-a", "provider-a", "reason", "fallback")
        assert builder._report.alternatives == []


class TestSetExecution:

    def test_set_execution(self):
        builder = EnhancedReportBuilder()
        builder.set_execution(score=85.0, time_ms=3200.0, iterations=1,
                              tokens=1200, cost=0.001, decision="accept",
                              confidence="high")
        assert builder._report.score == 85.0
        assert builder._report.execution_time_ms == 3200.0
        assert builder._report.iterations == 1
        assert builder._report.tokens_used == 1200
        assert builder._report.estimated_cost == 0.001
        assert builder._report.decision == "accept"
        assert builder._report.confidence == "high"

    def test_set_execution_defaults(self):
        builder = EnhancedReportBuilder()
        builder.set_execution(score=70.0, time_ms=1000.0, iterations=2)
        assert builder._report.tokens_used == 0
        assert builder._report.estimated_cost == 0.0
        assert builder._report.decision == "accept"
        assert builder._report.confidence == "medium"


class TestSetJudgeVerdict:

    def test_set_judge_verdict(self):
        builder = EnhancedReportBuilder()
        verdict = make_verdict(score=82.3)
        builder.set_judge_verdict(verdict)
        assert builder._report.judge_verdict is verdict
        assert builder._report.judge_verdict.overall_score == 82.3

    def test_set_judge_verdict_returns_builder(self):
        builder = EnhancedReportBuilder()
        result = builder.set_judge_verdict(make_verdict())
        assert result is builder


class TestSetProviderHealth:

    def test_set_provider_health(self):
        builder = EnhancedReportBuilder()
        builder.set_provider_health("healthy", 95.0)
        assert builder._report.provider_health == "healthy"
        assert builder._report.provider_health_score == 95.0

    def test_set_provider_health_degraded(self):
        builder = EnhancedReportBuilder()
        builder.set_provider_health("degraded", 60.0)
        assert builder._report.provider_health == "degraded"


class TestSetRankingInfo:

    def test_set_ranking_info(self):
        builder = EnhancedReportBuilder()
        builder.set_ranking_info(rank=1, impact=0.5, leader="gemini-3.5-flash")
        assert builder._report.model_rank_in_category == 1
        assert builder._report.rank_impact == 0.5
        assert builder._report.category_leader == "gemini-3.5-flash"

    def test_set_ranking_info_negative_impact(self):
        builder = EnhancedReportBuilder()
        builder.set_ranking_info(rank=3, impact=-0.2, leader="some-model")
        assert builder._report.rank_impact == -0.2


class TestBuild:

    def test_build_returns_report(self):
        builder = make_full_builder()
        report = builder.build()
        assert isinstance(report, EnhancedExecutionReport)
        assert report.task_id == "task-123"
        assert report.chosen_model == "gemini-3.5-flash"
        assert report.score == 85.0

    def test_build_resets_builder(self):
        builder = make_full_builder()
        report1 = builder.build()
        # After build, builder should be reset
        report2 = builder.build()
        assert report1.task_id == "task-123"
        assert report2.task_id == ""
        assert report2.score == 0.0


class TestFormatCompact:

    def test_format_compact_contains_key_info(self):
        builder = make_full_builder()
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)

        assert "V15 Execution Report" in output
        assert "gemini-3.5-flash" in output
        assert "code_generation" in output
        assert "moderate" in output
        assert "85.0" in output
        assert "accept" in output
        assert "healthy" in output

    def test_format_compact_shows_rank(self):
        builder = make_full_builder()
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)
        assert "#1" in output
        assert "↑0.5" in output

    def test_format_compact_shows_alternatives(self):
        builder = make_full_builder()
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)
        assert "llama-3.3-70b" in output

    def test_format_compact_shows_exploration_no(self):
        builder = make_full_builder()
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)
        assert "Exploration: NO" in output

    def test_format_compact_shows_exploration_yes(self):
        builder = EnhancedReportBuilder()
        builder.set_task("t-1", "summarization", "simple", "low")
        builder.set_model_selection(
            "qwen-plus", "qwen", "Exploring model", "exploration",
            is_exploration=True, exploration_reason="Testing diversity",
        )
        builder.set_execution(score=70.0, time_ms=1000, iterations=1)
        builder.set_provider_health("healthy", 90.0)
        builder.set_ranking_info(rank=2, impact=0.0, leader="qwen-plus")
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)
        assert "YES" in output

    def test_format_compact_shows_errors(self):
        builder = EnhancedReportBuilder()
        builder.set_task("t-2", "code_generation", "complex", "high")
        builder.set_model_selection("model-x", "provider-x", "reason", "fallback")
        builder.set_execution(score=30.0, time_ms=500, iterations=3, decision="reject")
        builder.set_provider_health("unhealthy", 20.0)
        builder.set_ranking_info(rank=5, impact=-1.0, leader="better-model")
        builder.add_error("Model timeout after 3 retries")
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)
        assert "ERROR" in output

    def test_format_compact_shows_judge_score(self):
        builder = make_full_builder()
        report = builder.build()
        output = EnhancedReportBuilder.format_compact(report)
        assert "Judge: 82.3" in output


class TestFormatJson:

    def test_format_json_serializable(self):
        builder = make_full_builder()
        report = builder.build()
        data = EnhancedReportBuilder.format_json(report)
        # Should be JSON-serializable
        json_str = json.dumps(data)
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_format_json_structure(self):
        builder = make_full_builder()
        report = builder.build()
        data = EnhancedReportBuilder.format_json(report)

        assert "task_id" in data
        assert "classification" in data
        assert "model_selection" in data
        assert "execution" in data
        assert "judge" in data
        assert "provider_health" in data
        assert "ranking" in data
        assert "errors" in data
        assert "warnings" in data

    def test_format_json_task_id(self):
        builder = make_full_builder()
        report = builder.build()
        data = EnhancedReportBuilder.format_json(report)
        assert data["task_id"] == "task-123"

    def test_format_json_judge_none(self):
        builder = EnhancedReportBuilder()
        builder.set_task("t-1", "cat", "simple", "low")
        builder.set_model_selection("m", "p", "r", "fallback")
        builder.set_execution(score=50.0, time_ms=100, iterations=1)
        builder.set_provider_health("healthy", 80.0)
        builder.set_ranking_info(rank=1, impact=0.0, leader="m")
        report = builder.build()
        data = EnhancedReportBuilder.format_json(report)
        assert data["judge"] is None

    def test_format_json_judge_populated(self):
        builder = make_full_builder()
        report = builder.build()
        data = EnhancedReportBuilder.format_json(report)
        assert data["judge"] is not None
        assert data["judge"]["overall_score"] == 82.3
        assert "dimensions" in data["judge"]

    def test_format_json_ranking(self):
        builder = make_full_builder()
        report = builder.build()
        data = EnhancedReportBuilder.format_json(report)
        assert data["ranking"]["rank_in_category"] == 1
        assert data["ranking"]["rank_impact"] == 0.5
        assert data["ranking"]["category_leader"] == "gemini-3.5-flash"


class TestFluentApi:

    def test_fluent_api_chaining(self):
        """All setters should return self for chaining."""
        verdict = make_verdict()
        builder = EnhancedReportBuilder()
        report = (
            builder
            .set_task("t-99", "translation", "simple", "low")
            .set_model_selection("model-a", "gemini", "Fast", "adaptive_scoring")
            .set_execution(score=90.0, time_ms=800, iterations=1)
            .set_judge_verdict(verdict)
            .set_provider_health("healthy", 98.0)
            .set_ranking_info(rank=1, impact=1.0, leader="model-a")
            .add_error("minor issue")
            .add_warning("soft warning")
            .build()
        )
        assert isinstance(report, EnhancedExecutionReport)
        assert report.task_id == "t-99"
        assert report.chosen_model == "model-a"
        assert report.score == 90.0
        assert len(report.errors) == 1
        assert len(report.warnings) == 1


class TestAddErrorWarning:

    def test_add_error(self):
        builder = EnhancedReportBuilder()
        builder.add_error("Something went wrong")
        assert "Something went wrong" in builder._report.errors

    def test_add_warning(self):
        builder = EnhancedReportBuilder()
        builder.add_warning("Rate limit approaching")
        assert "Rate limit approaching" in builder._report.warnings

    def test_multiple_errors(self):
        builder = EnhancedReportBuilder()
        builder.add_error("Error 1").add_error("Error 2")
        assert len(builder._report.errors) == 2
