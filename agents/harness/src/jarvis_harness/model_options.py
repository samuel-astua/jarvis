"""Which model to use, from the options of a command and the environment."""

import argparse
import os

from jarvis_harness.model import ModelInfo

LOCAL_URL = "http://127.0.0.1:11434/v1"  # Ollama on this computer.
SMALL_MODEL = "lfm3:1.7b"
MODEL_VARIABLE = "JARVIS_MODEL"
URL_VARIABLE = "JARVIS_MODEL_URL"
CONTEXT_VARIABLE = "JARVIS_MODEL_CONTEXT"
KEY_VARIABLE = "JARVIS_MODEL_KEY"  # Never an option, which other programs could see.
HELP = (
    f"The model is large by default. Set its name in {MODEL_VARIABLE}, its server in "
    f"{URL_VARIABLE} and, if the server needs them, {KEY_VARIABLE} and {CONTEXT_VARIABLE}. "
    "--small-model uses a small one on this computer instead, and ignores these variables."
)


class ModelOptionsError(Exception):
    """It is not clear which model to use. The text explains what to do."""


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", metavar="NAME", help=f"default: {MODEL_VARIABLE}")
    parser.add_argument("--url", help=f"model server, default: {URL_VARIABLE}")
    parser.add_argument(
        "--context",
        type=int,
        metavar="TOKENS",
        help="use less context than the model server allows, or set it for a server that does not "
        f"say how much it allows, default: {CONTEXT_VARIABLE}. Ollama says it",
    )
    parser.add_argument(
        "--small-model",
        action="store_true",
        help=f"use {SMALL_MODEL} with Ollama on this computer, or the small model of --model. "
        "It gets no tools for the memory, and code copies your words instead",
    )


def choose_model(options: argparse.Namespace) -> tuple[ModelInfo, str]:
    """Return the model and the key for its server. Raises ModelOptionsError."""
    name, url, context = options.model, options.url, options.context
    if options.small_model:
        # The key belongs to the server of the large model.
        key = os.environ.get(KEY_VARIABLE, "") if url else ""
        name, url = name or SMALL_MODEL, url or LOCAL_URL
    else:
        key = os.environ.get(KEY_VARIABLE, "")
        name, url = name or os.environ.get(MODEL_VARIABLE), url or os.environ.get(URL_VARIABLE)
        context = context if context is not None else _context()
    if not name or not url:
        raise ModelOptionsError(
            f"Which model? Set {MODEL_VARIABLE} and {URL_VARIABLE}, or use --model and --url. "
            "For a small model on this computer, use --small-model."
        )
    if context is not None and context < 1:
        raise ModelOptionsError("The context must be more than 0 tokens.")
    return ModelInfo(name=name, base_url=url, context_tokens=context), key


def _context() -> int | None:
    text = os.environ.get(CONTEXT_VARIABLE, "")
    if text and not text.isdecimal():
        raise ModelOptionsError(f"{CONTEXT_VARIABLE} must be a number of tokens, not {text!r}.")
    return int(text) if text else None
