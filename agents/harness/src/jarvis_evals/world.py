"""A temporary tool gateway for one eval, with a fixed clock and made-up notes."""

import subprocess
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from jarvis_evals.suite import SuiteError
from jarvis_harness.gateway import AGENT, DEFAULT_USER, Approvals

GATEWAY = Path(__file__).parents[4] / "services" / "tool-gateway"
PROGRAM = GATEWAY / "bin" / "tool-gateway"


@dataclass(frozen=True)
class World:
    """Where the temporary gateway is. `folder` has its settings, state and notes."""

    url: str
    folder: Path

    @property
    def keys(self) -> Path:
        return self.folder / "state" / "keys"


@contextmanager
def open_world(
    time: datetime, notes: Mapping[str, str], users: Sequence[str] = (DEFAULT_USER,)
) -> Generator[World]:
    """Start a gateway with the rules of example.yaml, so the evals test what we ship."""
    if not PROGRAM.exists():
        raise SuiteError(f"{PROGRAM} does not exist. Run `make build` first.")
    with TemporaryDirectory() as name:
        folder = Path(name)
        (folder / "notes").mkdir()
        for note, text in notes.items():
            (folder / "notes" / note).write_text(text, encoding="utf-8")
        settings: dict[str, Any] = yaml.safe_load((GATEWAY / "example.yaml").read_text("utf-8"))
        settings["listen"] = "127.0.0.1:0"  # Any free port.
        settings["users"] = list(users)
        settings["catalog"] = str(GATEWAY / "catalog.yaml")
        settings["servers"]["time"]["arguments"] = ["-now", time.isoformat()]
        settings["servers"]["notes"]["arguments"] = ["-folder", "notes"]
        path = folder / "settings.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")

        def command(*arguments: str) -> list[str]:
            return [str(PROGRAM), "-settings", str(path), *arguments]

        tools = list(settings["agents"][AGENT])
        _run(command("key", AGENT))
        with (folder / "gateway.log").open("w") as log:
            gateway = subprocess.Popen(  # noqa: S603
                command("serve"), stdout=subprocess.PIPE, stderr=log, text=True
            )
        try:
            assert gateway.stdout  # noqa: S101
            first = gateway.stdout.readline()
            if "http://" not in first:
                raise SuiteError(
                    f"The tool gateway did not start: {(folder / 'gateway.log').read_text()}"
                )
            _run(command("wait", *tools))
            _run(command("accept", *tools), "y\n" * len(tools))
            yield World(first.split()[-1].removesuffix("/mcp"), folder)
        finally:
            gateway.terminate()
            gateway.communicate()


def _run(command: list[str], answers: str = "") -> None:
    done = subprocess.run(command, input=answers, capture_output=True, text=True)  # noqa: S603
    if done.returncode:
        raise SuiteError(f"The tool gateway cannot be prepared: {done.stderr}")


class PreparedOwner:
    """Gives the answer of the eval to every question."""

    def __init__(self, approvals: Approvals, answer: str) -> None:
        self._approvals = approvals
        self._answer = answer

    def ask(self, approval: str) -> None:
        self._approvals.answer(approval, self._answer, "eval")

    def check(self) -> None:
        pass

    def stop(self) -> None:
        pass
