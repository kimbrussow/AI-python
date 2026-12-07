"""What each spoken command does — replace these bodies with your servo/motor code.

Each function runs in its own thread and receives ``stop``, a ``threading.Event`` that
is set when "end <command>" is heard. Loop with ``while not stop.wait(seconds):`` so
the thread exits as soon as it is asked to; returning on its own also ends the command.
"""

import threading

TICK_S = 1.0


def _repeat(verb: str, stop: threading.Event) -> None:
    count = 0
    print(f"  spyder: {verb}", flush=True)
    while not stop.wait(TICK_S):
        count += 1
        print(f"  spyder: still {verb} ({count}s)", flush=True)
    print(f"  spyder: no longer {verb}", flush=True)


def sit(stop: threading.Event) -> None:
    _repeat("sitting", stop)


def stand(stop: threading.Event) -> None:
    _repeat("standing", stop)


def halt(stop: threading.Event) -> None:
    _repeat("stopped", stop)


def turn_left(stop: threading.Event) -> None:
    _repeat("turning left", stop)


def turn_right(stop: threading.Event) -> None:
    _repeat("turning right", stop)


def walk(stop: threading.Event) -> None:
    _repeat("walking", stop)


ACTIONS = {
    "sit": sit,
    "stop": halt,
    "stand": stand,
    "turn left": turn_left,
    "turn right": turn_right,
    "walk": walk,
}
