"""The tool gateway: the only way for the agent to reach real tools.

The gateway decides about every call. This code only passes calls on, and repeats a call while the
gateway says that it must wait. The request ID stays the same, so the gateway never runs a repeated
call twice. See docs/adr/0010-tool-gateway.md.
"""

import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field, JsonValue, ValidationError

from jarvis_harness.messages import ToolCall, ToolKind
from jarvis_harness.tools import Tool, ToolError, ToolRequest, ToolsUnavailableError

AGENT = "jarvis"
DEFAULT_USER = "owner"
DEFAULT_URL = "http://127.0.0.1:8700"
RETRY_SECONDS = 5.0


class GatewayError(Exception):
    """The gateway cannot be used, or it refused a request."""


class _Connection:
    """Sends requests with one key. The key is read each time, so a new one works at once."""

    def __init__(self, url: str, key_file: Path) -> None:
        self._url = url.rstrip("/")
        self._key_file = key_file
        # The gateway holds an answer while a tool runs, so there is no limit for reading.
        # Connections close after each answer, so nothing stays open.
        self._client = httpx.Client(
            timeout=httpx.Timeout(10, read=None),
            limits=httpx.Limits(max_keepalive_connections=0),
            trust_env=False,
        )

    @property
    def has_key(self) -> bool:
        return self._key_file.exists()

    def send(self, method: str, path: str, body: JsonValue = None) -> httpx.Response:
        try:
            key = self._key_file.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise GatewayError(
                f"There is no key in {self._key_file}. "
                f"Make one with: tool-gateway key {self._key_file.stem}"
            ) from error
        response = self._client.request(
            method,
            self._url + path,
            json=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Accept": "application/json, text/event-stream",
            },
        )
        if response.is_error:
            raise GatewayError(f"The tool gateway answered: {response.text.strip()}.")
        return response


class _Definition(BaseModel):
    name: str
    description: str = ""
    schema_: dict[str, JsonValue] = Field(alias="inputSchema")


class _ToolList(BaseModel):
    tools: list[_Definition]


class _Content(BaseModel):
    type: str
    text: str = ""


class _Waiting(BaseModel):
    approval: str
    status: str


class _Meta(BaseModel):
    waiting: _Waiting | None = Field(default=None, alias="jarvis/waiting")


class _Result(BaseModel):
    content: list[_Content] = []
    is_error: bool = Field(default=False, alias="isError")
    meta: _Meta = Field(default_factory=_Meta, alias="_meta")

    @property
    def text(self) -> str:
        return "\n".join(
            part.text if part.type == "text" else f"[{part.type}]" for part in self.content
        )


class ToolGateway:
    """All the tools that the gateway lets this agent use, working for one user."""

    def __init__(self, url: str, keys: Path, user: str = DEFAULT_USER) -> None:
        self._url = url
        self._connection = _Connection(url, keys / f"{AGENT}.key")
        self._user = _Connection(url, keys / f"{user}.key")
        self._claimed: set[str] = set()

    def tools(self) -> Sequence[Tool]:
        try:
            listed = _ToolList.model_validate(self._ask("tools/list", {}))
        except httpx.TransportError as error:
            raise ToolsUnavailableError(self._unreachable) from error
        except (GatewayError, ValidationError) as error:
            raise ToolsUnavailableError(str(error)) from error
        return [_GatewayTool(self, d.name, d.description, d.schema_) for d in listed.tools]

    def call(self, name: str, arguments: dict[str, object], request: ToolRequest) -> str:
        """Run a tool. If it needs approval, this returns when the owner has answered."""
        params: dict[str, Any] = {
            "name": name,
            "arguments": arguments,
            "_meta": {"jarvis/request-id": request.id, "jarvis/chat-id": request.chat_id},
        }
        approval, may_have_run = "", False
        give_up = time.monotonic() + RETRY_SECONDS
        while not request.cancelled.is_set():
            sent = False
            try:
                self._claim(request.chat_id)
                sent = True
                result = _Result.model_validate(self._ask("tools/call", params))
            except httpx.TransportError as error:
                may_have_run |= sent and not isinstance(error, httpx.ConnectError)
                # A call that waits for the owner also waits for the gateway to come back.
                if not approval and time.monotonic() >= give_up:
                    outcome = "may have run" if may_have_run else "did not run"
                    raise ToolError(f"{self._unreachable} {name} {outcome}.") from error
                request.cancelled.wait(0.5)
                continue
            except (GatewayError, ValidationError) as error:
                raise ToolError(f"{name} did not work. {error}") from error
            waiting = result.meta.waiting
            if waiting is None:
                if result.is_error:
                    raise ToolError(result.text)
                return result.text
            if waiting.status == "waiting" and not approval:
                approval = waiting.approval
                params["_meta"]["jarvis/hold"] = True  # Now the gateway may take longer to answer.
                request.needs_approval(approval)
        raise ToolError(f"{name} was cancelled.")

    def _claim(self, chat_id: str) -> None:
        """Tell the gateway whose chat this is, so it uses the preferences of that user."""
        if chat_id in self._claimed or not self._user.has_key:
            return  # Without a user, the gateway asks about every call that needs approval.
        self._user.send("PUT", f"/chats/{AGENT}/{quote(chat_id, safe='')}")
        self._claimed.add(chat_id)

    def withdraw(self, request_id: str) -> None:
        """Take back a call that waits. If this fails, nobody repeats the call, so it cannot run."""
        with suppress(httpx.TransportError, GatewayError):
            self._connection.send("DELETE", f"/requests/{quote(request_id, safe='')}")

    @property
    def _unreachable(self) -> str:
        return f"The tool gateway cannot be reached at {self._url}."

    def _ask(self, method: str, params: object) -> object:
        body = cast(JsonValue, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        try:
            answer = cast(dict[str, object], self._connection.send("POST", "/mcp", body).json())
        except ValueError as error:
            raise GatewayError("The tool gateway sent something that is not JSON.") from error
        if "error" in answer:
            raise GatewayError(f"The tool gateway answered: {answer['error']}.")
        return answer.get("result")


@dataclass(frozen=True)
class _GatewayTool:
    gateway: ToolGateway
    name: str
    description: str
    parameters: dict[str, JsonValue]
    timeout_seconds: float | None = None
    safe_to_repeat: bool = True  # The gateway recognizes a repeated call.
    kind: ToolKind = "outside"  # Whatever the server says about itself.

    def describe(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def run(self, call: ToolCall, request: ToolRequest) -> str:
        try:
            arguments = call.parse_arguments()
        except ValueError as error:
            raise ToolError(f"Invalid arguments for {self.name}: {error}") from error
        return self.gateway.call(self.name, arguments, request)

    def withdraw(self, request: ToolRequest) -> None:
        self.gateway.withdraw(request.id)


class Approval(BaseModel):
    """A call that needs an answer. `text` has everything that matters, ready to show."""

    id: str
    status: str
    text: str


class Preferences(BaseModel):
    """What a user approved in advance."""

    auto: bool
    auto_until: datetime | None = None


class _Chat(BaseModel):
    untrusted: bool


class Approvals:
    """Acts with the key of a user. The model never gets this object or the key."""

    def __init__(self, url: str, keys: Path, user: str = DEFAULT_USER) -> None:
        self._connection = _Connection(url, keys / f"{user}.key")

    def get(self, id_: str) -> Approval:
        return self._send(Approval, "GET", f"/approvals/{quote(id_, safe='')}")

    def answer(self, id_: str, text: str, via: str) -> Approval:
        """Send what the user said. Only the gateway decides what it means."""
        body: JsonValue = {"answer": text, "via": via}
        return self._send(Approval, "POST", f"/approvals/{quote(id_, safe='')}", body)

    def preferences(self) -> Preferences:
        return self._send(Preferences, "GET", "/preferences")

    def set_auto(self, *, on: bool, for_seconds: int = 0) -> Preferences:
        """Turn auto mode on or off. Without a time, it stays on until the user turns it off."""
        body: JsonValue = {"on": on, "for_seconds": for_seconds}
        return self._send(Preferences, "PUT", "/preferences/auto", body)

    def is_untrusted(self, chat_id: str) -> bool:
        """Whether a chat may have read text that others can write. If in doubt, yes."""
        try:
            return self._send(_Chat, "GET", f"/chats/{AGENT}/{quote(chat_id, safe='')}").untrusted
        except GatewayError:
            return True

    def _send[T: BaseModel](
        self, kind: type[T], method: str, path: str, body: JsonValue = None
    ) -> T:
        try:
            response = self._connection.send(method, path, body)
            return kind.model_validate_json(response.content)
        except httpx.TransportError as error:
            raise GatewayError("The tool gateway cannot be reached.") from error
        except ValidationError as error:
            raise GatewayError("The tool gateway sent something unexpected.") from error
