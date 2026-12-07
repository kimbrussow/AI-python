import threading

import pytest

from robot_commands import CommandRunner, Request, parse_commands


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Walk.", [Request(False, "walk")]),
        ("Turn left!", [Request(False, "turn left")]),
        ("End walk.", [Request(True, "walk")]),
        ("And sit.", [Request(True, "sit")]),
        ("Please stand up", [Request(False, "stand")]),
        ("Sit, then end walk", [Request(False, "sit"), Request(True, "walk")]),
        ("turn right and walk", [Request(False, "turn right"), Request(False, "walk")]),
        ("What a lovely day", []),
        ("turn around", []),
        ("Don't walk.", []),
        ("do not end sit", []),
        ("never turn left, walk", [Request(False, "walk")]),
    ],
)
def test_parse_commands(text, expected):
    assert parse_commands(text) == expected


def blocking_action(started, finished):
    def action(stop):
        started.set()
        stop.wait()
        finished.set()

    return action


def make_runner():
    started, finished = threading.Event(), threading.Event()
    log = []
    runner = CommandRunner({"walk": blocking_action(started, finished)}, log=log.append)
    return runner, started, finished, log


def test_start_runs_until_end():
    runner, started, finished, _ = make_runner()
    assert runner.start("walk")
    assert started.wait(1)
    assert runner.running() == ["walk"]
    assert not finished.is_set()
    assert runner.end("walk")
    assert finished.is_set()
    assert runner.running() == []


def test_starting_a_running_command_does_not_duplicate_it():
    runner, started, _, log = make_runner()
    runner.start("walk")
    started.wait(1)
    assert not runner.start("walk")
    assert "[walk] already running" in log
    runner.end_all()


def test_ending_an_idle_command_is_harmless():
    runner, _, _, log = make_runner()
    assert not runner.end("walk")
    assert "[walk] is not running" in log


def test_threads_run_side_by_side_and_end_independently():
    events = {name: (threading.Event(), threading.Event()) for name in ("sit", "walk")}
    runner = CommandRunner(
        {name: blocking_action(*pair) for name, pair in events.items()}, log=lambda _: None
    )
    runner.handle(Request(False, "sit"))
    runner.handle(Request(False, "walk"))
    events["sit"][0].wait(1)
    events["walk"][0].wait(1)
    runner.handle(Request(True, "walk"))
    assert events["walk"][1].is_set()
    assert not events["sit"][1].is_set()
    assert runner.running() == ["sit"]
    runner.end_all()
    assert events["sit"][1].is_set()


def test_action_that_returns_on_its_own_frees_its_slot():
    done = threading.Event()
    runner = CommandRunner({"sit": lambda stop: done.set()}, log=lambda _: None)
    runner.start("sit")
    done.wait(1)
    for _ in range(100):
        if not runner.running():
            break
        threading.Event().wait(0.01)
    assert runner.running() == []
    assert runner.start("sit")


def test_failing_action_does_not_raise_in_the_caller(capsys):
    def boom(stop):
        raise RuntimeError("servo jammed")

    runner = CommandRunner({"walk": boom}, log=lambda _: None)
    runner.start("walk")
    for _ in range(100):
        if "servo jammed" in capsys.readouterr().err:
            break
        threading.Event().wait(0.01)
    else:
        pytest.fail("error was not reported")


def test_unknown_command_is_rejected():
    runner, *_ = make_runner()
    with pytest.raises(KeyError):
        runner.start("fly")
