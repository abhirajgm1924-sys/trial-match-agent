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


class FakeOpenAIError(Exception):
    """OpenAI/Azure style: int status in .status_code, a string in .code."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.code = "rate_limit_exceeded"


def test_retries_openai_style_errors():
    outcomes = [FakeOpenAIError(429), "ok"]

    def call():
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    assert llm.with_retries(call) == "ok"


class APIConnectionError(Exception):
    """Same class name as the OpenAI SDK's error for 'no reply at all'."""


def test_retries_network_errors():
    outcomes = [APIConnectionError("getaddrinfo failed"), ConnectionError("reset"), "ok"]

    def call():
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    assert llm.with_retries(call) == "ok"


def test_httpx_read_error_is_network_error():
    class NetworkError(Exception):  # mimics httpx's class tree
        pass

    class ReadError(NetworkError):
        pass

    assert llm.is_network_error(ReadError("[WinError 10054] connection forcibly closed"))


def test_wrapped_connection_reset_is_network_error():
    class SdkError(Exception):
        pass

    try:
        try:
            raise ConnectionResetError(10054, "forcibly closed")
        except ConnectionResetError as inner:
            raise SdkError("request failed") from inner
    except SdkError as outer:
        assert llm.is_network_error(outer)
    assert not llm.is_network_error(ValueError("bad input"))
