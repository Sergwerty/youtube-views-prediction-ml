import pytest
from fastapi.testclient import TestClient

from webapp.backend.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:   # runs the startup: models and data are loaded once
        yield c
