"""Spoken movement commands, each running in its own thread until told to end.

    "walk"       -> starts the walk thread
    "end walk"   -> signals the walk thread to stop and waits for it

Python cannot kill a thread from outside, so every action receives a
``threading.Event`` and must return promptly once it is set (``stop.wait(dt)`` in
place of ``time.sleep(dt)`` does that for free).
"""

import sys
import threading
from collections.abc import Callable, Mapping
from typing import NamedTuple

from wake_word import normalize

COMMANDS = ("sit", "stop", "stand", "turn left", "turn right", "walk")
END_WORD = "end"
# "End walk." is often transcribed "And walk." when it is the whole utterance.
END_WORD_AT_START = (END_WORD, "and")
JOIN_TIMEOUT_S = 5.0
NEGATIONS = ("don't", "dont", "do not", "not", "never", "no")

Action = Callable[[threading.Event], None]


class Request(NamedTuple):
    end: bool
    command: str


def parse_commands(text: str, commands: tuple[str, ...] = COMMANDS) -> list[Request]:
    """Every command in ``text``, in spoken order: 'walk then end sit' -> walk, end sit."""
    words = normalize(text)
    # Longest first, so a multi-word command wins over any one-word prefix of it.
    phrases = sorted((normalize(command) for command in commands), key=len, reverse=True)
    requests: list[Request] = []
    i = 0
    while i < len(words):
        end_words = END_WORD_AT_START if i == 0 else (END_WORD,)
        end = words[i] in end_words
        start = i + 1 if end else i
        match = next((p for p in phrases if words[start : start + len(p)] == p), None)
        if match is None:
            i += 1
            continue
        if not _negated(words, i):
            requests.append(Request(end=end, command=" ".join(match)))
        i = start + len(match)
    return requests


def _negated(words: list[str], index: int) -> bool:
    """'don't walk' / 'do not sit' rule the command out rather than request it."""
    return any(
        words[max(0, index - len(negation)) : index] == negation
        for negation in (n.split() for n in NEGATIONS)
    )


class CommandRunner:
    """Owns one thread per running command; starting a command that already runs is a no-op."""

    def __init__(self, actions: Mapping[str, Action], log: Callable[[str], None] = print) -> None:
        self.actions = dict(actions)
        self.log = log
        self._lock = threading.Lock()
        self._running: dict[str, tuple[threading.Thread, threading.Event]] = {}

    def commands(self) -> tuple[str, ...]:
        return tuple(self.actions)

    def running(self) -> list[str]:
        with self._lock:
            return [name for name, (thread, _) in self._running.items() if thread.is_alive()]

    def start(self, command: str) -> bool:
        action = self.actions.get(command)
        if action is None:
            raise KeyError(f"Unknown command {command!r}")
        with self._lock:
            current = self._running.get(command)
            if current and current[0].is_alive():
                self.log(f"[{command}] already running")
                return False
            stop = threading.Event()
            thread = threading.Thread(
                target=self._run, args=(command, action, stop), name=f"cmd-{command}", daemon=True
            )
            self._running[command] = (thread, stop)
            thread.start()
        self.log(f"[{command}] started")
        return True

    def end(self, command: str, timeout: float = JOIN_TIMEOUT_S) -> bool:
        with self._lock:
            entry = self._running.pop(command, None)
        if entry is None or not entry[0].is_alive():
            self.log(f"[{command}] is not running")
            return False
        thread, stop = entry
        stop.set()
        thread.join(timeout)
        if thread.is_alive():
            self.log(f"[{command}] did not stop within {timeout:g}s")
        else:
            self.log(f"[{command}] ended")
        return True

    def end_all(self, timeout: float = JOIN_TIMEOUT_S) -> None:
        for command in self.running():
            self.end(command, timeout)

    def handle(self, request: Request) -> bool:
        return self.end(request.command) if request.end else self.start(request.command)

    def _run(self, command: str, action: Action, stop: threading.Event) -> None:
        try:
            action(stop)
        except Exception as error:  # noqa: BLE001 — a failing action must not kill the listener
            print(f"[{command}] failed: {error!r}", file=sys.stderr, flush=True)
        finally:
            with self._lock:
                entry = self._running.get(command)
                if entry and entry[1] is stop:
                    del self._running[command]
