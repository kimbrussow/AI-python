#!/usr/bin/env python3
"""'Hey spyder' voice control: wake word, spoken reply, one thread per movement command.

    ./.venv/bin/python spyder.py --device USB --speaker USB

    "hey spyder"            -> speaker says "Yes master", then commands are accepted
    "walk" / "turn left"    -> starts that command's thread (sit, stop, stand, turn left,
                               turn right, walk); several can run at once
    "end walk" / "end sit"  -> stops that command's thread
    "goodbye"               -> stops every thread and exits

"hey spyder walk" in one breath works too. What each command physically does lives in
spyder_actions.py.
"""

import argparse

from robot_commands import COMMANDS, END_WORD, CommandRunner, parse_commands
from spyder_actions import ACTIONS
from tts import Speaker
from voice_assistant import EXIT_WORDS, Assistant, Responder, add_arguments, run
from wake_word import WakeWordDetector, normalize

WAKE_PHRASE = "hey spyder"
# Exact match: fuzzy matching would also wake on "the spider" in ordinary speech.
WAKE_PHRASES = (WAKE_PHRASE, "hey spider")
WAKE_THRESHOLD = 1.0
ACKNOWLEDGEMENT = "Yes master."
FAREWELL = "Goodbye master."


def _contains_phrase(words: list[str], phrase: str) -> bool:
    target = normalize(phrase)
    return any(words[i : i + len(target)] == target for i in range(len(words)))


class SpyderAssistant(Assistant):
    """Stays awake after the wake word so "end walk" needs no second "hey spyder"."""

    def __init__(self, detector: WakeWordDetector, speaker: Speaker, runner: CommandRunner):
        super().__init__(detector=detector, speaker=speaker, responder=Responder())
        self.runner = runner
        self.awake = False

    def handle_turn(self, transcript: str) -> None:
        if self.stop_event.is_set():
            return
        detection = self.detector.detect(transcript)
        if detection is not None:
            self.awake = True
            self.speak(ACKNOWLEDGEMENT)
            text = detection.command
        elif self.awake:
            text = transcript
        else:
            return
        if not text.strip():
            return

        words = normalize(text)
        if any(_contains_phrase(words, phrase) for phrase in EXIT_WORDS):
            self.speak(FAREWELL)
            self.runner.end_all()
            self.shutdown()
            return

        requests = parse_commands(text, self.runner.commands())
        if not requests:
            print(f"[spyder] not a command: {text!r}", flush=True)
        for request in requests:
            self.runner.handle(request)

    def finish(self) -> None:
        self.runner.end_all()
        super().finish()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_arguments(parser, default_wake_words=WAKE_PHRASES, default_wake_threshold=WAKE_THRESHOLD)
    args = parser.parse_args()
    args.keyterms += [*COMMANDS, *(f"{END_WORD} {command}" for command in COMMANDS)]
    run(args, lambda detector, speaker: SpyderAssistant(detector, speaker, CommandRunner(ACTIONS)))


if __name__ == "__main__":
    main()
