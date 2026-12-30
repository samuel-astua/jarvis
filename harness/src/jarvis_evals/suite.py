"""Eval suites, written as YAML or JSON files."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import AwareDatetime, Field, ValidationError, model_validator

from jarvis_evals.checks import Check
from jarvis_harness.messages import Record
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS

type Inputs = Annotated[tuple[str, ...], Field(min_length=1)]


class SuiteError(Exception):
    """The suite file cannot be used."""


class Case(Record):
    """One task: what the user says and how to check the result."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    input: str | Inputs
    checks: tuple[Check, ...] = Field(min_length=1)
    tags: tuple[str, ...] = ()
    notes: dict[str, str] = Field(default_factory=dict[str, str])
    # What the owner says each time a tool needs approval.
    owner_answer: str = Field(default="no", pattern=r"\S")
    # Prepared answers, used in place of the agent. This is how the judge itself is tested.
    answers: tuple[str, ...] | None = None

    @property
    def inputs(self) -> tuple[str, ...]:
        return (self.input,) if isinstance(self.input, str) else self.input

    @model_validator(mode="after")
    def _one_answer_per_input(self) -> Self:
        if self.answers is not None and len(self.answers) != len(self.inputs):
            raise ValueError("`answers` needs one answer for each input")
        return self


class Suite(Record):
    """A set of cases that share the same made-up world: a fixed time and some notes."""

    name: str = Field(pattern=r"^[a-z0-9-]+$")
    description: str = ""
    runs: int = Field(default=3, ge=1)
    max_model_calls: int = Field(default=40, ge=1)
    tool_timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    time: AwareDatetime = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
    notes: dict[str, str] = Field(default_factory=dict[str, str])
    cases: tuple[Case, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [case.id for case in self.cases]
        repeated = sorted({id_ for id_ in ids if ids.count(id_) > 1})
        if repeated:
            raise ValueError(f"these case IDs are used more than once: {', '.join(repeated)}")
        return self

    @property
    def fingerprint(self) -> str:
        """Changes whenever the suite changes."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def load_suite(path: Path) -> Suite:
    """Read a suite. JSON files work too, because JSON is valid YAML."""
    try:
        return Suite.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except OSError as error:
        raise SuiteError(f"Cannot read {path}: {error.strerror}") from error
    except yaml.YAMLError as error:
        raise SuiteError(f"{path} is not valid YAML or JSON: {error}") from error
    except ValidationError as error:
        problems = [
            f"  {'.'.join(str(part) for part in item['loc']) or 'file'}: {item['msg']}"
            for item in error.errors()
        ]
        raise SuiteError("\n".join([f"{path} has mistakes:", *problems])) from error
