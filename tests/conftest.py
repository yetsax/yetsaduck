import pytest

from yetsaduck.robots import WalkingDuck


@pytest.fixture(scope="session")
def duck() -> WalkingDuck:
    """One walking duck for all tests. Tests call reset() before they use it."""
    return WalkingDuck()
