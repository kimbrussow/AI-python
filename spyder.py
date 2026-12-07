#!/usr/bin/env python3
"""'Hey spyder' voice control, fully offline on a Raspberry Pi 5 with faster-whisper.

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
import signal
import sys

from robot_commands import CommandRunner, parse_commands
from spyder_actions import ACTIONS
from tts import BACKENDS, Speaker
from voice_assistant import EXIT_WORDS, Assistant, Responder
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list-devices", action="store_true", help="show audio devices and exit")
    parser.add_argument("--device", help="input device index or name substring (e.g. 'USB')")
    parser.add_argument("--speaker", help="output device index or name substring (e.g. 'USB')")
    parser.add_argument("--sample-rate", type=int, help="override the capture sample rate")
    parser.add_argument("--wav", help="use a 16-bit mono WAV instead of the mic (no hardware)")

    whisper = parser.add_argument_group("faster-whisper")
    whisper.add_argument(
        "--model", default="base.en", help="tiny.en (fastest), base.en, small.en (most accurate)"
    )
    whisper.add_argument("--compute-type", default="int8", help="CTranslate2 precision")
    whisper.add_argument("--threads", type=int, default=4, help="CPU threads (Pi 5 has 4 cores)")
    whisper.add_argument("--beam-size", type=int, default=1, help="higher is slower, more accurate")

    vad = parser.add_argument_group("utterance detection")
    vad.add_argument(
        "--speech-ratio", type=float, default=3.0, help="how much louder than background is speech"
    )
    vad.add_argument("--min-rms", type=float, default=200.0, help="never treat quieter as speech")
    vad.add_argument("--silence-ms", type=int, default=700, help="pause that ends an utterance")

    parser.add_argument(
        "--wake-word",
        action="append",
        dest="wake_words",
        help=f"wake phrase, repeatable (default: {', '.join(map(repr, WAKE_PHRASES))})",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=WAKE_THRESHOLD,
        help="per-word similarity needed to accept the wake phrase (0-1, 1 = exact)",
    )
    parser.add_argument("--tts-backend", default="auto", choices=("auto", *BACKENDS))
    parser.add_argument("--voice", default="en", help="espeak-ng voice, e.g. 'en-gb'")
    parser.add_argument("--words-per-minute", type=int, default=165)
    parser.add_argument("--piper-model", help="path to a piper .onnx voice model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import sounddevice as sd

    from audio_io import list_devices, pick_sample_rate, resolve_device
    from whisper_stt import (
        BLOCK_MS,
        UtteranceSegmenter,
        WhisperTranscriber,
        utterances,
        wav_blocks,
    )

    if args.list_devices:
        list_devices()
        return

    transcriber = WhisperTranscriber(
        model=args.model,
        compute_type=args.compute_type,
        threads=args.threads,
        beam_size=args.beam_size,
    )
    detector = WakeWordDetector(tuple(args.wake_words or WAKE_PHRASES), args.wake_threshold)
    speaker = Speaker(
        backend=args.tts_backend,
        device=args.speaker,
        voice=args.voice,
        words_per_minute=args.words_per_minute,
        piper_model=args.piper_model,
    )
    assistant = SpyderAssistant(detector, speaker, CommandRunner(ACTIONS))
    segmenter = UtteranceSegmenter(
        block_ms=BLOCK_MS,
        speech_ratio=args.speech_ratio,
        min_rms=args.min_rms,
        silence_ms=args.silence_ms,
    )

    def mic_blocks():
        for block in assistant.audio_chunks():
            if assistant.speaking.is_set():
                segmenter.reset()
                continue
            yield block

    def until_stopped(blocks):
        for block in blocks:
            if assistant.stop_event.is_set():
                return
            yield block

    signal.signal(signal.SIGINT, lambda *_: assistant.shutdown())
    signal.signal(signal.SIGTERM, lambda *_: assistant.shutdown())

    def listen(blocks, sample_rate: int) -> None:
        phrases = ", ".join(repr(phrase) for phrase in detector.keyterms())
        print(f"[spyder] listening — say {phrases}. Ctrl+C to stop.", flush=True)
        for audio in utterances(until_stopped(blocks), segmenter):
            text = transcriber.transcribe(audio, sample_rate)
            if text:
                print(f"> {text}", flush=True)
                assistant.handle_turn(text)

    assistant.start()
    try:
        if args.wav:
            sample_rate, blocks = wav_blocks(args.wav)
            listen(blocks, sample_rate)
        else:
            device = resolve_device(args.device)
            sample_rate = args.sample_rate or pick_sample_rate(device)
            stream = sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=int(sample_rate * BLOCK_MS / 1000),
                device=device,
                channels=1,
                dtype="int16",
                callback=assistant.audio_callback,
            )
            with stream:
                listen(mic_blocks(), sample_rate)
    except KeyboardInterrupt:
        pass
    finally:
        assistant.finish()
        print("[spyder] stopped", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
