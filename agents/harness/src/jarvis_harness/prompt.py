"""Asks the owner in the terminal whether a call may run. This is plain code, not the model."""

import select
import sys
import termios

from jarvis_harness.gateway import Approvals, GatewayError

QUESTION = "yes, no, always, or tell the agent what to do: "


class TerminalPrompt:
    """Shows one call at a time and sends the answer to the gateway.

    It never blocks, because the call can also be answered in another terminal. Without a real
    terminal it does not read anything, so text from a pipe can never approve a call.
    """

    def __init__(self, approvals: Approvals) -> None:
        self._approvals = approvals
        self._approval = ""
        self._reading = False

    def ask(self, approval: str) -> None:
        self._approval = approval
        try:
            text = self._approvals.get(approval).text
        except GatewayError as error:
            self._elsewhere(str(error))
            return
        print(f"\n{text}", end="", file=sys.stderr)
        if not sys.stdin.isatty():
            self._elsewhere("This is not a terminal, so you cannot answer here.")
            return
        # Whatever was typed before the question is not an answer to it.
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        self._reading = True
        self._show_question()

    def check(self) -> None:
        if not self._reading or not select.select([sys.stdin], [], [], 0)[0]:
            return
        line = sys.stdin.readline()
        if not line:  # Ctrl-D
            print(file=sys.stderr)
            self._elsewhere("Not answered.")
        elif not line.strip():
            self._show_question()
        else:
            self._reading = False
            try:
                self._approvals.answer(self._approval, line, "agent prompt")
            except GatewayError as error:
                self._elsewhere(str(error))

    def stop(self) -> None:
        if self._reading:
            self._reading = False
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            print("\nThis question is closed.", file=sys.stderr)

    def _show_question(self) -> None:
        print(QUESTION, end="", file=sys.stderr, flush=True)

    def _elsewhere(self, reason: str) -> None:
        self._reading = False
        print(
            f"{reason} Answer in another terminal: tool-gateway answer {self._approval}",
            file=sys.stderr,
        )
