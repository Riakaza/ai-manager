"""Tests pour la detection de problemes bloquants."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.blocking import BlockingDetector, Severity


@pytest.fixture
def detector():
    return BlockingDetector()


SECURE_CODE = '''import os
from fastapi import FastAPI, Depends

app = FastAPI()
SECRET_KEY = os.getenv("SECRET_KEY")
JWT_SECRET = os.environ.get("JWT_SECRET", "")

def get_db():
    return Database(os.getenv("DATABASE_URL"))
'''

INSECURE_HARDCODED_SECRET = '''from fastapi import FastAPI

app = FastAPI()
SECRET_KEY = "SUPER_SECRET_KEY_DONT_USE_IN_PROD"

@app.get("/users")
def get_users():
    return {"users": []}
'''

INSECURE_JWT_SECRET = '''import jwt

JWT_SECRET = "abc123"

def create_token(user_id):
    return jwt.encode({"sub": user_id}, JWT_SECRET)
'''

INSECURE_API_KEY = '''import requests

API_KEY = "my-key-12345"

def call_service():
    return requests.get("https://api.example.com", headers={"Authorization": API_KEY})
'''

INSECURE_PASSWORD = '''
DATABASE_PASSWORD = "admin123"
password = "supersecret"
'''

INSECURE_MULTIPLE = '''from fastapi import FastAPI

SECRET_KEY = "hardcoded_secret_value"
JWT_SECRET = "jwt_secret_123"
API_KEY = "sk-abc123def456"
password = "admin"
'''

SETTINGS_BASED = '''from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    SECRET_KEY: str
    JWT_SECRET: str

settings = Settings()
SECRET_KEY = settings.SECRET_KEY
'''

ENV_BASED = '''import os

SECRET_KEY = os.getenv("SECRET_KEY")
JWT_SECRET = os.environ["JWT_SECRET"]
API_KEY = os.environ.get("API_KEY", "")
password = os.getenv("DB_PASSWORD")
'''

EVAL_CODE = '''
def process(data):
    result = eval(data)
    exec(f"print({result})")
    return result
'''

INCOMPLETE_CODE = '''class UserService:
    def create_user(self):
        pass

    def get_user(self):
        pass

    def update_user(self):
        pass

    def delete_user(self):
        ...

    def list_users(self):
        ...

    def validate(self):
        ...
'''


class TestSecretDetection:
    """Tests specifiques pour la detection de secrets hardcodes."""

    def test_blocks_hardcoded_secret_key(self, detector):
        result = detector.analyze(INSECURE_HARDCODED_SECRET)
        assert result.has_blockers
        assert result.critical_count >= 1
        messages = [i.message for i in result.issues]
        assert any("SECRET_KEY" in m for m in messages)

    def test_blocks_hardcoded_jwt_secret(self, detector):
        result = detector.analyze(INSECURE_JWT_SECRET)
        assert result.has_blockers
        assert result.critical_count >= 1
        messages = [i.message for i in result.issues]
        assert any("JWT_SECRET" in m for m in messages)

    def test_blocks_hardcoded_api_key(self, detector):
        result = detector.analyze(INSECURE_API_KEY)
        assert result.has_blockers
        assert result.critical_count >= 1
        messages = [i.message for i in result.issues]
        assert any("API_KEY" in m for m in messages)

    def test_blocks_hardcoded_password(self, detector):
        result = detector.analyze(INSECURE_PASSWORD)
        assert result.has_blockers
        assert result.critical_count >= 1

    def test_blocks_multiple_secrets(self, detector):
        result = detector.analyze(INSECURE_MULTIPLE)
        assert result.critical_count >= 3

    def test_blocks_placeholder_secrets(self, detector):
        code = 'SECRET_KEY = "SUPER_SECRET_KEY_DONT_USE_IN_PROD"'
        result = detector.analyze(code)
        assert result.critical_count >= 1

    def test_blocks_short_secret(self, detector):
        code = 'JWT_SECRET = "secret"'
        result = detector.analyze(code)
        assert result.critical_count >= 1

    def test_accepts_os_getenv(self, detector):
        result = detector.analyze(ENV_BASED)
        secret_issues = [i for i in result.issues if "secret" in i.message.lower() or "SECRET" in i.message]
        assert len(secret_issues) == 0

    def test_accepts_settings_based(self, detector):
        result = detector.analyze(SETTINGS_BASED)
        secret_issues = [i for i in result.issues if i.category == "security" and "hardcode" in i.message.lower()]
        assert len(secret_issues) == 0

    def test_accepts_empty_string(self, detector):
        code = 'SECRET_KEY = ""'
        result = detector.analyze(code)
        secret_issues = [i for i in result.issues if "SECRET_KEY" in i.message]
        assert len(secret_issues) == 0

    def test_accepts_none(self, detector):
        code = 'SECRET_KEY = None'
        result = detector.analyze(code)
        secret_issues = [i for i in result.issues if "SECRET_KEY" in i.message]
        assert len(secret_issues) == 0

    def test_fix_instruction_is_precise(self, detector):
        result = detector.analyze(INSECURE_HARDCODED_SECRET)
        for issue in result.issues:
            if "SECRET_KEY" in issue.message:
                assert "os.getenv" in issue.fix_instruction
                assert ".env" in issue.fix_instruction

    def test_provides_line_number(self, detector):
        result = detector.analyze(INSECURE_HARDCODED_SECRET)
        for issue in result.issues:
            if "SECRET_KEY" in issue.message:
                assert "ligne" in issue.line_hint


class TestOtherBlockers:
    """Tests pour les autres types de blockers."""

    def test_secure_code_no_blockers(self, detector):
        result = detector.analyze(SECURE_CODE)
        assert not result.has_blockers
        assert result.critical_count == 0

    def test_detects_eval(self, detector):
        result = detector.analyze(EVAL_CODE)
        assert result.critical_count >= 1
        messages = [i.message for i in result.issues]
        assert any("eval" in m.lower() for m in messages)

    def test_detects_exec(self, detector):
        result = detector.analyze(EVAL_CODE)
        messages = [i.message for i in result.issues]
        assert any("exec" in m.lower() for m in messages)

    def test_detects_incomplete_code(self, detector):
        result = detector.analyze(INCOMPLETE_CODE)
        assert result.high_count >= 1

    def test_task_completeness_endpoint_missing(self, detector):
        code = "def helper(): return True"
        result = detector.analyze(code, task="Cree un endpoint API REST")
        messages = [i.message for i in result.issues]
        assert any("endpoint" in m.lower() or "route" in m.lower() for m in messages)

    def test_task_completeness_class_missing(self, detector):
        code = "x = 1\ny = 2"
        result = detector.analyze(code, task="Cree une class UserService")
        messages = [i.message for i in result.issues]
        assert any("class" in m.lower() for m in messages)

    def test_task_completeness_tests_missing(self, detector):
        code = "def main(): pass"
        result = detector.analyze(code, task="Ecris des tests pytest")
        messages = [i.message for i in result.issues]
        assert any("test" in m.lower() for m in messages)


class TestBlockerDecisionIntegration:
    """Tests verifiant que les blockers empechent la validation."""

    def test_high_score_with_blocker_still_blocks(self, detector):
        """Meme avec du bon code autour, un secret hardcode bloque."""
        code = '''import os
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel

app = FastAPI()
SECRET_KEY = "SUPER_SECRET_KEY_DONT_USE_IN_PROD"

class User(BaseModel):
    username: str
    email: str

@app.post("/users")
def create_user(user: User):
    return {"id": 1, "username": user.username}

@app.get("/users/{user_id}")
def get_user(user_id: int):
    if user_id < 0:
        raise HTTPException(status_code=404)
    return {"id": user_id}
'''
        result = detector.analyze(code, task="Cree une API FastAPI")
        assert result.has_blockers
        assert result.critical_count >= 1

    def test_no_false_positive_on_comments(self, detector):
        code = '''import os
# SECRET_KEY = "this is a comment"
SECRET_KEY = os.getenv("SECRET_KEY")
'''
        result = detector.analyze(code)
        secret_issues = [i for i in result.issues if "SECRET_KEY" in i.message]
        assert len(secret_issues) == 0
