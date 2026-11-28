import pytest

from trialmatch import llm


class FakeApiError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_retries_temporary_errors_then_succeeds():
    outcomes = [FakeApiError(503), FakeApiError(429), "ok"]

    def call():
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    assert llm.with_retries(call) == "ok"
    assert outcomes == []


def test_does_not_retry_permanent_errors():
    calls = []

    def call():
        calls.append(1)
        raise FakeApiError(400)  # bad request: retrying won't help

    with pytest.raises(FakeApiError):
        llm.with_retries(call)
    assert len(calls) == 1


def test_gives_up_after_max_attempts():
    calls = []

    def call():
        calls.append(1)
        raise FakeApiError(503)

    with pytest.raises(FakeApiError):
        llm.with_retries(call, attempts=3)
    assert len(calls) == 3
