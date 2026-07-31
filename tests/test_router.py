"""Tests pour le routage des taches."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.config import Config
from core.registry import ModelRegistry
from core.router import TaskRouter
from core.types import TaskRequest, TaskTier


@pytest.fixture
def config():
    return Config()


@pytest.fixture
def registry(config):
    return ModelRegistry(config)


@pytest.fixture
def router(config, registry):
    return TaskRouter(config, registry)


class TestTaskRouter:
    def test_routes_to_default_model(self, router):
        request = TaskRequest(prompt="Hello world")
        model = router.route(request)
        assert model is not None
        assert model.provider == "gemini"

    def test_routes_security_to_high_tier(self, router):
        request = TaskRequest(prompt="Ajoute l'authentification JWT")
        model = router.route(request)
        assert model.id == "gemini-3.5-flash"

    def test_routes_simple_to_low_tier(self, router):
        request = TaskRequest(prompt="Cree une simple function helper")
        model = router.route(request)
        assert model.tier == TaskTier.LOW

    def test_respects_preferred_model(self, router):
        request = TaskRequest(
            prompt="Test",
            preferred_model="gemini-3.5-flash"
        )
        model = router.route(request)
        assert model.id == "gemini-3.5-flash"

    def test_respects_preferred_provider(self, router):
        request = TaskRequest(
            prompt="Test",
            preferred_provider="gemini"
        )
        model = router.route(request)
        assert model.provider == "gemini"

    def test_respects_explicit_tier(self, router):
        request = TaskRequest(
            prompt="Something",
            tier=TaskTier.HIGH,
        )
        model = router.route(request)
        assert model.tier == TaskTier.HIGH
