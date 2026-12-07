import queue
import threading

from robot_commands import COMMANDS, CommandRunner
from spyder import (
    ACKNOWLEDGEMENT,
    FAREWELL,
    WAKE_PHRASES,
    WAKE_THRESHOLD,
    SpyderAssistant,
)
from wake_word import WakeWordDetector


class FakeSpeaker:
    def say(self, text):
        pass


def make_assistant():
    stopped = {}

    def make_action(name):
        def action(stop):
            stop.wait()
            stopped[name] = True

        return action

    runner = CommandRunner({name: make_action(name) for name in COMMANDS}, log=lambda _: None)
    assistant = SpyderAssistant(WakeWordDetector(WAKE_PHRASES, WAKE_THRESHOLD), FakeSpeaker(), runner)
    return assistant, runner, stopped


def spoken(assistant):
    out = []
    while True:
        try:
            out.append(assistant.speech_queue.get_nowait())
        except queue.Empty:
            return out


def test_commands_before_the_wake_word_are_ignored():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("walk")
    assert runner.running() == []
    assert spoken(assistant) == []


def test_wake_word_answers_yes_master():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("Hey spider.")
    assert spoken(assistant) == [ACKNOWLEDGEMENT]
    assert assistant.awake
    assert runner.running() == []


def test_wake_word_then_commands_start_and_end_threads():
    assistant, runner, stopped = make_assistant()
    assistant.handle_turn("Hey Spyder")
    assistant.handle_turn("Sit.")
    assistant.handle_turn("Walk.")
    assert sorted(runner.running()) == ["sit", "walk"]
    assistant.handle_turn("End walk.")
    assert runner.running() == ["sit"]
    assert stopped == {"walk": True}
    assistant.handle_turn("End sit.")
    assert runner.running() == []
    assert stopped == {"walk": True, "sit": True}


def test_command_in_the_same_breath_as_the_wake_word():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("Hey spider, turn left.")
    assert spoken(assistant) == [ACKNOWLEDGEMENT]
    assert runner.running() == ["turn left"]
    runner.end_all()


def test_goodbye_ends_every_thread_and_shuts_down():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("hey spyder walk")
    assistant.handle_turn("turn right")
    spoken(assistant)
    assistant.handle_turn("goodbye")
    assert runner.running() == []
    assert spoken(assistant) == [FAREWELL]
    assert assistant.stop_event.is_set()


def test_stop_listening_is_not_the_stop_command():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("hey spyder")
    assistant.handle_turn("stop listening")
    assert "stop" not in runner.running()
    assert assistant.stop_event.is_set()


def test_finish_ends_running_threads():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("hey spyder stand")
    assistant._speech_thread = threading.Thread(target=lambda: None)
    assistant._speech_thread.start()
    assistant.finish()
    assert runner.running() == []


def test_similar_sounding_speech_does_not_wake():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("The spider will walk.")
    assert not assistant.awake
    assert runner.running() == []


def test_turns_after_shutdown_are_ignored():
    assistant, runner, _ = make_assistant()
    assistant.handle_turn("hey spyder")
    assistant.shutdown()
    assistant.handle_turn("walk")
    assert runner.running() == []
