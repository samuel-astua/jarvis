"""Which model is used."""

import argparse

import pytest

from jarvis_harness.cli import main
from jarvis_harness.model import ModelInfo
from jarvis_harness.model_options import (
    CONTEXT_VARIABLE,
    KEY_VARIABLE,
    LOCAL_URL,
    MODEL_VARIABLE,
    SMALL_MODEL,
    URL_VARIABLE,
    ModelOptionsError,
    add_model_options,
    choose_model,
)


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        MODEL_VARIABLE: "large",
        URL_VARIABLE: "https://a/v1",
        CONTEXT_VARIABLE: "128000",
        KEY_VARIABLE: "k",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def choose(*arguments: str) -> tuple[ModelInfo, str]:
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    return choose_model(parser.parse_args(arguments))


def test_the_large_model_comes_from_the_environment() -> None:
    assert choose() == (
        ModelInfo(name="large", base_url="https://a/v1", context_tokens=128000),
        "k",
    )
    info, _ = choose("--model", "other", "--context", "9000")
    assert (info.name, info.base_url, info.context_tokens) == ("other", "https://a/v1", 9000)


def test_a_small_model_never_uses_the_server_of_the_large_one_or_its_key() -> None:
    assert choose("--small-model") == (ModelInfo(name=SMALL_MODEL, base_url=LOCAL_URL), "")
    info, key = choose("--small-model", "--model", "tiny", "--url", "http://b/v1")
    assert (info.name, info.base_url, key) == ("tiny", "http://b/v1", "k")


@pytest.mark.parametrize("missing", [MODEL_VARIABLE, URL_VARIABLE])
def test_without_a_model_the_agent_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    monkeypatch.delenv(missing)

    assert main(["Hi", "--no-memory"]) == 2

    assert "--small-model" in capsys.readouterr().err


@pytest.mark.parametrize("context", ["0", "many", "-5"])
def test_a_wrong_context_is_explained(monkeypatch: pytest.MonkeyPatch, context: str) -> None:
    monkeypatch.setenv(CONTEXT_VARIABLE, context)

    with pytest.raises(ModelOptionsError):
        choose()
