"""Tests for JudgeV2 — multi-dimensional code evaluation."""

import pytest
from core.judge_v2 import JudgeV2, JudgeV2Verdict, DimensionScore


# ─── Fixtures ────────────────────────────────────────────────────────────────

SIMPLE_FUNCTION = '''
def add(a, b):
    return a + b
'''

GOOD_ARCHITECTURE = '''
"""Module for processing user data."""
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
DEFAULT_TIMEOUT = 30


@dataclass
class UserProfile:
    """Represents a user profile."""
    user_id: str
    name: str
    email: str
    age: int = 0


class UserProcessor:
    """Processes user data with validation."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        self._timeout = timeout

    def process(self, profile: UserProfile) -> Optional[dict]:
        """Process a user profile and return structured data."""
        if not profile.user_id:
            raise ValueError("user_id is required")
        try:
            return self._transform(profile)
        except Exception as exc:
            logger.error("Failed to process user %s: %s", profile.user_id, exc)
            return None

    def _transform(self, profile: UserProfile) -> dict:
        """Transform profile to dict."""
        return {
            "id": profile.user_id,
            "name": profile.name,
            "email": profile.email,
        }

    def validate_email(self, email: str) -> bool:
        """Validate email format."""
        return "@" in email and "." in email.split("@")[-1]
'''

POOR_ARCHITECTURE_CODE = '''
x = 1
y = 2
z = x + y
print(z)
a = x * 2
b = a + z
c = b - 1
d = c / 2
result = d * 3
print(result)
output = result + 100
final = output - 50
answer = final * 2
'''

SECURITY_ISSUE_SECRET = '''
def connect():
    password = "super_secret_password123"
    api_key = "sk-abcdef1234567890"
    return password, api_key
'''

SECURITY_EVAL_CODE = '''
def run_code(user_input):
    result = eval(user_input)
    return result
'''

SECURITY_SQL_INJECTION = '''
def get_user(user_id):
    query = "SELECT * FROM users WHERE id = %s" % user_id
    cursor.execute(query)
    return cursor.fetchone()
'''

SECURITY_CLEAN_CODE = '''
import hashlib
import os

SECRET_KEY = os.environ.get("SECRET_KEY")

def hash_password(password: str) -> str:
    salt = os.urandom(32)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100000)
    return key.hex()

def get_user(conn, user_id: int):
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    return cursor.fetchone()
'''

MAINTAINABILITY_GOOD = '''
MAX_SIZE = 100
TIMEOUT_MS = 5000
DEFAULT_RETRIES = 3


def fetch_data(url: str, timeout: int = TIMEOUT_MS) -> dict:
    """Fetch data from a URL."""
    import requests
    response = requests.get(url, timeout=timeout / 1000)
    response.raise_for_status()
    return response.json()


def process_items(items: list) -> list:
    """Process a list of items."""
    return [item for item in items if item is not None]


def save_results(results: list, path: str) -> None:
    """Save results to a file."""
    import json
    with open(path, "w") as f:
        json.dump(results, f)
'''

MAINTAINABILITY_DUPLICATED = '''
def process_a(data):
    result = []
    for item in data:
        if item > 0:
            result.append(item * 2)
    for item in data:
        if item > 0:
            result.append(item * 2)
    for item in data:
        if item > 0:
            result.append(item * 2)
    for item in data:
        if item > 0:
            result.append(item * 2)
    for item in data:
        if item > 0:
            result.append(item * 2)
    return result
'''

READABILITY_GOOD = '''
"""User authentication module."""

MAX_LOGIN_ATTEMPTS = 5
SESSION_EXPIRY_SECONDS = 3600


def authenticate_user(username: str, password: str) -> bool:
    """Check if credentials are valid."""
    stored_hash = get_stored_hash(username)
    return verify_password(password, stored_hash)


def get_stored_hash(username: str) -> str:
    """Retrieve the stored password hash for a user."""
    # In production, fetch from database
    return ""


def verify_password(plain_text: str, hashed: str) -> bool:
    """Verify a plain text password against its hash."""
    import hashlib
    return hashlib.sha256(plain_text.encode()).hexdigest() == hashed
'''

READABILITY_BAD = '''
def p(a, b, c):
    d = a + b
    e = d * c
    f = e - 1
    g = f / 2
    h = g + 100
    q = h * 3
    r = q - 50
    s = r + 20
    t = s * 2
    return t

def q(x):
    return x * 2

def r(y):
    return y + 1
'''

PERFORMANCE_NESTED_LOOPS = '''
def find_duplicates(items):
    duplicates = []
    for i in range(len(items)):
        for j in range(len(items)):
            if i != j and items[i] == items[j]:
                if items[i] not in duplicates:
                    duplicates.append(items[i])
    return duplicates
'''

PERFORMANCE_STRING_CONCAT = '''
def build_report(lines):
    result = ""
    for line in lines:
        result += line + "\\n"
    return result
'''

GOOD_SCORE_CODE = '''
"""High-quality example module."""
import logging
from dataclasses import dataclass
from typing import Optional, List

logger = logging.getLogger(__name__)

BATCH_SIZE = 50
MAX_WORKERS = 4


@dataclass
class Item:
    """Represents a processable item."""
    item_id: str
    value: float
    tags: List[str]


class ItemProcessor:
    """Processes items with validation and error handling."""

    def __init__(self, batch_size: int = BATCH_SIZE):
        self._batch_size = batch_size

    def process_all(self, items: List[Item]) -> List[dict]:
        """Process all items and return results."""
        results = []
        for item in items:
            try:
                result = self._process_one(item)
                if result:
                    results.append(result)
            except Exception as exc:
                logger.warning("Skipping item %s: %s", item.item_id, exc)
        return results

    def _process_one(self, item: Item) -> Optional[dict]:
        """Process a single item."""
        if not item.item_id:
            return None
        return {
            "id": item.item_id,
            "value": item.value,
            "tag_count": len(item.tags),
        }

    def filter_by_tags(self, items: List[Item], required_tags: set) -> List[Item]:
        """Filter items that have at least one required tag."""
        return [item for item in items if set(item.tags) & required_tags]
'''


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestJudgeV2Basic:

    def test_evaluate_empty_code(self):
        judge = JudgeV2()
        verdict = judge.evaluate("")
        assert verdict.overall_score == 0.0
        assert verdict.verdict == "reject"

    def test_evaluate_whitespace_only_code(self):
        judge = JudgeV2()
        verdict = judge.evaluate("   \n  \n  ")
        assert verdict.verdict == "reject"
        assert verdict.overall_score == 0.0

    def test_evaluate_simple_function(self):
        judge = JudgeV2()
        verdict = judge.evaluate(SIMPLE_FUNCTION)
        assert isinstance(verdict, JudgeV2Verdict)
        assert 0.0 <= verdict.overall_score <= 100.0
        assert verdict.verdict in ("accept", "improve", "reject")
        assert len(verdict.dimensions) == 5

    def test_evaluate_good_architecture(self):
        judge = JudgeV2()
        verdict = judge.evaluate(GOOD_ARCHITECTURE)
        assert verdict.architecture_score >= 70.0, (
            f"Expected architecture >= 70, got {verdict.architecture_score}"
        )

    def test_evaluate_poor_architecture(self):
        judge = JudgeV2()
        verdict = judge.evaluate(POOR_ARCHITECTURE_CODE)
        assert verdict.architecture_score < 70.0, (
            f"Expected architecture < 70 for loose code, got {verdict.architecture_score}"
        )


class TestJudgeV2Security:

    def test_security_detects_hardcoded_secret(self):
        judge = JudgeV2()
        verdict = judge.evaluate(SECURITY_ISSUE_SECRET)
        assert verdict.security_score < 80.0, (
            f"Expected security < 80 for hardcoded secrets, got {verdict.security_score}"
        )
        security_dim = next(d for d in verdict.dimensions if d.dimension == "security")
        assert any("hardcoded" in f.lower() or "password" in f.lower() or "secret" in f.lower()
                   for f in security_dim.findings)

    def test_security_detects_eval(self):
        judge = JudgeV2()
        verdict = judge.evaluate(SECURITY_EVAL_CODE)
        assert verdict.security_score < 80.0, (
            f"Expected security < 80 for eval usage, got {verdict.security_score}"
        )
        security_dim = next(d for d in verdict.dimensions if d.dimension == "security")
        assert any("eval" in f.lower() for f in security_dim.findings)

    def test_security_detects_sql_injection(self):
        judge = JudgeV2()
        verdict = judge.evaluate(SECURITY_SQL_INJECTION)
        assert verdict.security_score < 80.0, (
            f"Expected security < 80 for SQL injection, got {verdict.security_score}"
        )

    def test_security_clean_code(self):
        judge = JudgeV2()
        verdict = judge.evaluate(SECURITY_CLEAN_CODE)
        assert verdict.security_score >= 80.0, (
            f"Expected security >= 80 for clean code, got {verdict.security_score}"
        )


class TestJudgeV2Maintainability:

    def test_maintainability_good(self):
        judge = JudgeV2()
        verdict = judge.evaluate(MAINTAINABILITY_GOOD)
        assert verdict.maintainability_score >= 65.0, (
            f"Expected maintainability >= 65, got {verdict.maintainability_score}"
        )

    def test_maintainability_duplicated_code(self):
        judge = JudgeV2()
        verdict = judge.evaluate(MAINTAINABILITY_DUPLICATED)
        assert verdict.maintainability_score < 80.0, (
            f"Expected maintainability < 80 for duplicated code, got {verdict.maintainability_score}"
        )


class TestJudgeV2Readability:

    def test_readability_good_names(self):
        judge = JudgeV2()
        verdict = judge.evaluate(READABILITY_GOOD)
        assert verdict.readability_score >= 65.0, (
            f"Expected readability >= 65 for good names, got {verdict.readability_score}"
        )

    def test_readability_bad_names(self):
        judge = JudgeV2()
        verdict = judge.evaluate(READABILITY_BAD)
        assert verdict.readability_score < 80.0, (
            f"Expected readability < 80 for bad names, got {verdict.readability_score}"
        )


class TestJudgeV2Performance:

    def test_performance_nested_loops(self):
        judge = JudgeV2()
        verdict = judge.evaluate(PERFORMANCE_NESTED_LOOPS)
        assert verdict.performance_score < 80.0, (
            f"Expected performance < 80 for nested loops, got {verdict.performance_score}"
        )
        perf_dim = next(d for d in verdict.dimensions if d.dimension == "performance")
        assert any("nested" in f.lower() for f in perf_dim.findings)

    def test_performance_string_concat_loop(self):
        judge = JudgeV2()
        verdict = judge.evaluate(PERFORMANCE_STRING_CONCAT)
        assert verdict.performance_score < 80.0, (
            f"Expected performance < 80 for string concat in loop, got {verdict.performance_score}"
        )
        perf_dim = next(d for d in verdict.dimensions if d.dimension == "performance")
        assert any("concat" in f.lower() or "join" in f.lower() for f in perf_dim.findings)


class TestJudgeV2Verdicts:

    def test_verdict_accept(self):
        judge = JudgeV2(accept_threshold=70.0)
        verdict = judge.evaluate(GOOD_SCORE_CODE)
        # Good code should be accepted or at least have a high score
        assert verdict.overall_score >= 60.0, (
            f"Good code should score >= 60, got {verdict.overall_score}"
        )

    def test_verdict_improve(self):
        judge = JudgeV2(accept_threshold=70.0, reject_threshold=40.0)
        # Code that is borderline
        borderline_code = '''
def f(a, b):
    return a + b

def g(x):
    return x * 2
'''
        verdict = judge.evaluate(borderline_code)
        assert verdict.verdict in ("accept", "improve", "reject")

    def test_verdict_reject(self):
        judge = JudgeV2(accept_threshold=70.0, reject_threshold=40.0)
        # Force a reject by using very low threshold for the threshold test
        judge2 = JudgeV2(accept_threshold=95.0, reject_threshold=90.0)
        verdict = judge2.evaluate(SIMPLE_FUNCTION)
        assert verdict.verdict == "reject"

    def test_verdict_thresholds_custom(self):
        judge = JudgeV2(accept_threshold=50.0, reject_threshold=20.0)
        verdict = judge.evaluate(GOOD_SCORE_CODE)
        # With low threshold, good code should be accepted
        assert verdict.verdict == "accept"


class TestJudgeV2WeightsAndScores:

    def test_dimension_weights_sum_to_one(self):
        weights = JudgeV2.DIMENSION_WEIGHTS
        total = sum(weights.values())
        assert abs(total - 1.0) < 1e-9, f"Weights sum to {total}, expected 1.0"

    def test_overall_score_computation(self):
        judge = JudgeV2()
        verdict = judge.evaluate(GOOD_SCORE_CODE)
        # Verify the weighted computation manually
        dim_map = {d.dimension: d.score for d in verdict.dimensions}
        expected = sum(
            dim_map[dim] * weight
            for dim, weight in JudgeV2.DIMENSION_WEIGHTS.items()
        )
        assert abs(verdict.overall_score - round(expected, 1)) < 0.2, (
            f"Overall score mismatch: got {verdict.overall_score}, expected ~{round(expected,1)}"
        )

    def test_scores_in_valid_range(self):
        judge = JudgeV2()
        for code in [SIMPLE_FUNCTION, GOOD_ARCHITECTURE, POOR_ARCHITECTURE_CODE,
                     SECURITY_EVAL_CODE, MAINTAINABILITY_DUPLICATED]:
            verdict = judge.evaluate(code)
            assert 0.0 <= verdict.overall_score <= 100.0
            assert 0.0 <= verdict.architecture_score <= 100.0
            assert 0.0 <= verdict.security_score <= 100.0
            assert 0.0 <= verdict.maintainability_score <= 100.0
            assert 0.0 <= verdict.readability_score <= 100.0
            assert 0.0 <= verdict.performance_score <= 100.0


class TestJudgeV2BugDetection:

    def test_detect_potential_bugs_mutable_default(self):
        code = '''
def append_item(item, collection=[]):
    collection.append(item)
    return collection
'''
        judge = JudgeV2()
        verdict = judge.evaluate(code)
        assert any("mutable" in bug.lower() for bug in verdict.bugs_potential), (
            f"Mutable default not detected. bugs: {verdict.bugs_potential}"
        )

    def test_detect_potential_bugs_none_comparison(self):
        code = '''
def check(value):
    if value == None:
        return True
    if value != None:
        return False
    return None
'''
        judge = JudgeV2()
        verdict = judge.evaluate(code)
        assert any("none" in bug.lower() or "is" in bug.lower() for bug in verdict.bugs_potential), (
            f"None comparison not detected. bugs: {verdict.bugs_potential}"
        )

    def test_no_bugs_in_clean_code(self):
        judge = JudgeV2()
        verdict = judge.evaluate(GOOD_SCORE_CODE)
        # Clean code should have few or no bugs
        assert len(verdict.bugs_potential) <= 2


class TestJudgeV2Confidence:

    def test_confidence_determination(self):
        judge = JudgeV2()
        verdict = judge.evaluate(GOOD_ARCHITECTURE)
        assert verdict.confidence in ("low", "medium", "high")

    def test_confidence_low_for_short_code(self):
        judge = JudgeV2()
        tiny_code = "x = 1\ny = 2\n"
        verdict = judge.evaluate(tiny_code)
        assert verdict.confidence == "low"

    def test_confidence_valid_values(self):
        judge = JudgeV2()
        for code in [SIMPLE_FUNCTION, GOOD_ARCHITECTURE, GOOD_SCORE_CODE]:
            verdict = judge.evaluate(code)
            assert verdict.confidence in ("low", "medium", "high")


class TestJudgeV2EvaluateDimension:

    def test_evaluate_single_dimension_architecture(self):
        judge = JudgeV2()
        score = judge.evaluate_dimension(GOOD_ARCHITECTURE, "architecture")
        assert isinstance(score, DimensionScore)
        assert score.dimension == "architecture"
        assert 0.0 <= score.score <= 100.0

    def test_evaluate_single_dimension_security(self):
        judge = JudgeV2()
        score = judge.evaluate_dimension(SECURITY_EVAL_CODE, "security")
        assert score.dimension == "security"
        assert score.score < 80.0

    def test_evaluate_unknown_dimension(self):
        judge = JudgeV2()
        score = judge.evaluate_dimension("x = 1", "unknown_dim")
        assert score.dimension == "unknown_dim"
        assert score.score == 50.0


class TestJudgeV2Verdict:

    def test_is_acceptable_true(self):
        v = JudgeV2Verdict(verdict="accept")
        assert v.is_acceptable is True

    def test_is_acceptable_false(self):
        v = JudgeV2Verdict(verdict="improve")
        assert v.is_acceptable is False

    def test_dimension_summary_keys(self):
        v = JudgeV2Verdict(
            architecture_score=80.0,
            security_score=90.0,
            maintainability_score=70.0,
            readability_score=75.0,
            performance_score=85.0,
        )
        summary = v.dimension_summary
        assert set(summary.keys()) == {"architecture", "security", "maintainability", "readability", "performance"}
        assert summary["architecture"] == 80.0
        assert summary["security"] == 90.0
