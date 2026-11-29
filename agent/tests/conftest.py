import pytest

from src.config import CLEAN_DATA_PATH
from src.demo_service import DecisionDemoService


@pytest.fixture(scope="session")
def demo_service():
    if not CLEAN_DATA_PATH.is_file():
        pytest.skip("Integration tests require the local research data and model assets documented in README.md")
    return DecisionDemoService()


@pytest.fixture(scope="session")
def donghuamen_bundle(demo_service):
    return demo_service.analyze(
        "东华门街道",
        "2020-11-01~2020-11-07",
        "东城区",
    )
