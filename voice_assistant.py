#!/usr/bin/env python3
"""Wake-word voice loop for a Raspberry Pi 5: USB mic in, USB speaker out.

Audio is captured from a USB microphone with sounddevice and streamed to AssemblyAI's
Universal-Streaming API. Every finalized turn is checked for the wake phrase; the words
that follow it are the command, answered out loud through a USB speaker.

    ./.venv/bin/python voice_assistant.py --device USB --speaker USB

    "hey pi, what time is it"        -> spoken time
    "hey pi"  ... "what time is it"  -> asks "yes?" first, then answers

Replies come from a handler of your choice (``--respond-command``), so the recognition,
wake word and audio plumbing stay independent of what the assistant actually says.
"""

import argparse
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable

import sounddevice as sd
from assemblyai.streaming.v3 import (
    BeginEvent,
    Encoding,
    RealTimeError,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    TerminationEvent,
    TurnEvent,
)

from audio_io import list_devices, pick_sample_rate, resolve_device
from tts import BACKENDS, Speaker, TTSError
from wake_word import DEFAULT_PHRASE, DEFAULT_THRESHOLD, WakeWordDetector

BLOCK_MS = 50
TERMINATE_TIMEOUT_S = 60.0
ACKNOWLEDGEMENT = "Yes?"
EXIT_WORDS = ("goodbye", "good bye", "stop listening", "shut down", "go to sleep")
RESPONSE_TIMEOUT_S = 15
WAV_TAIL_S = 2


def builtin_response(command: str) -> str:
    """Answers that need no configuration, so the loop is useful out of the box."""
    if "time" in command:
        return f"It is {time.strftime('%-I:%M %p')}."
    if "date" in command or "day is it" in command:
        return f"Today is {time.strftime('%A, %B %-d')}."
    return f"You said: {command}"


class Responder:
    """Turns a recognized command into words to speak."""

    def __init__(self, respond_command: str | None = None) -> None:
        self.respond_command = respond_command

    def reply(self, command: str) -> str:
        if not self.respond_command:
            return builtin_response(command)
        try:
            result = subprocess.run(
                self.respond_command,
                shell=True,
                input=command.encode("utf-8"),
                capture_output=True,
                check=False,
                timeout=RESPONSE_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return "The response handler timed out."
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip()
            print(f"[responder] exit {result.returncode}: {detail}", file=sys.stderr, flush=True)
            return "The response handler failed."
        return result.stdout.decode("utf-8", "replace").strip() or "I have no answer for that."


class Assistant:
    def __init__(
        self,
        detector: WakeWordDetector,
        speaker: Speaker,
        responder: Responder,
        follow_up: bool = True,
    ) -> None:
        self.detector = detector
        self.speaker = speaker
        self.responder = responder
        self.follow_up = follow_up
        self.audio_queue: queue.Queue[bytes | None] = queue.Queue()
        self.speech_queue: queue.Queue[str | None] = queue.Queue()
        self.stop_event = threading.Event()
        # Set while audio is playing, so the assistant never transcribes its own voice.
        self.speaking = threading.Event()
        self.awaiting_command = False
        self._speech_thread = threading.Thread(target=self._speech_worker, daemon=True)

    # -- audio capture -------------------------------------------------------
    def audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"[audio] {status}", file=sys.stderr, flush=True)
        if self.speaking.is_set():
            return
        self.audio_queue.put(bytes(indata))

    def audio_chunks(self):
        while True:
            chunk = self.audio_queue.get()
            if chunk is None:
                return
            yield chunk

    # -- speaking ------------------------------------------------------------
    def speak(self, text: str) -> None:
        self.speech_queue.put(text)

    def _speech_worker(self) -> None:
        while True:
            text = self.speech_queue.get()
            if text is None:
                return
            self.speaking.set()
            try:
                self.speaker.say(text)
            except TTSError as error:
                print(f"[tts] {error}", file=sys.stderr, flush=True)
            finally:
                self._drain_audio()
                self.speaking.clear()

    def _drain_audio(self) -> None:
        """Discard microphone blocks buffered during playback (echo of our own reply)."""
        while True:
            try:
                chunk = self.audio_queue.get_nowait()
            except queue.Empty:
                return
            if chunk is None:
                self.audio_queue.put(None)
                return

    # -- transcript handling -------------------------------------------------
    def handle_turn(self, transcript: str) -> None:
        detection = self.detector.detect(transcript)
        if detection is None:
            if not self.awaiting_command:
                return
            command = transcript.strip()
        else:
            command = detection.command
        self.awaiting_command = False

        if not command:
            self.awaiting_command = self.follow_up
            self.speak(ACKNOWLEDGEMENT)
            return

        print(f"> {command}", flush=True)
        if any(word in command.lower() for word in EXIT_WORDS):
            self.speak("Goodbye.")
            self.shutdown()
            return
        self.speak(self.responder.reply(command))

    def shutdown(self) -> None:
        self.stop_event.set()
        self.audio_queue.put(None)

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self._speech_thread.start()

    def finish(self) -> None:
        self.speech_queue.put(None)
        self._speech_thread.join(timeout=RESPONSE_TIMEOUT_S)


def build_client(api_key: str, args: argparse.Namespace, detector: WakeWordDetector, rate: int):
    client = RealTimeTranscriber(
        RealTimeTranscriberOptions(terminate_timeout=TERMINATE_TIMEOUT_S),
        api_key=api_key,
    )
    parameters = RealTimeParameters(
        sample_rate=rate,
        encoding=Encoding.pcm_s16le,
        speech_model=args.speech_model,
        language_codes=[args.language_code],
        format_turns=True,
        keyterms_prompt=detector.keyterms() + args.keyterms,
    )
    return client, parameters


def add_arguments(
    parser: argparse.ArgumentParser,
    default_wake_words: tuple[str, ...] = (DEFAULT_PHRASE,),
    default_wake_threshold: float = DEFAULT_THRESHOLD,
) -> None:
    """Microphone, speaker, wake word and recognition flags shared by every assistant."""
    parser.set_defaults(default_wake_words=default_wake_words)
    parser.add_argument("--list-devices", action="store_true", help="show audio devices and exit")
    parser.add_argument("--device", help="input device index or name substring (e.g. 'USB')")
    parser.add_argument("--speaker", help="output device index or name substring (e.g. 'USB')")
    parser.add_argument("--sample-rate", type=int, help="override the capture sample rate")
    parser.add_argument(
        "--wav", help="stream a 16-bit mono WAV instead of the mic (smoke test without hardware)"
    )
    parser.add_argument(
        "--wake-word",
        action="append",
        dest="wake_words",
        help=f"wake phrase, repeatable (default: {', '.join(map(repr, default_wake_words))})",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=default_wake_threshold,
        help="per-word similarity needed to accept the wake phrase (0-1)",
    )
    parser.add_argument("--tts-backend", default="auto", choices=("auto", *BACKENDS))
    parser.add_argument("--voice", default="en", help="espeak-ng voice, e.g. 'en-gb'")
    parser.add_argument("--words-per-minute", type=int, default=165)
    parser.add_argument("--piper-model", help="path to a piper .onnx voice model")
    parser.add_argument("--speech-model", default="universal-streaming-english")
    parser.add_argument("--language-code", default="en")
    parser.add_argument("--keyterms", nargs="*", default=[], help="extra words to bias recognition")


def wav_chunks(path: str, stop_event: threading.Event):
    """Play a 16-bit mono WAV at real-time pace, then trailing silence to close the turn."""
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise SystemExit("WAV must be 16-bit mono PCM.")
        frames_per_block = int(wav.getframerate() * BLOCK_MS / 1000)
        data = wav.readframes(wav.getnframes()) + bytes(2 * wav.getframerate() * WAV_TAIL_S)
    block = 2 * frames_per_block
    # AssemblyAI rejects packets shorter than 20 ms, so pad the last one with silence.
    data += bytes(-len(data) % block)
    for offset in range(0, len(data), block):
        if stop_event.is_set():
            return
        yield data[offset : offset + block]
        time.sleep(BLOCK_MS / 1000)


def wav_sample_rate(path: str) -> int:
    with wave.open(path, "rb") as wav:
        return wav.getframerate()


def run(args: argparse.Namespace, make_assistant: Callable[[WakeWordDetector, Speaker], Assistant]):
    """Connect to AssemblyAI and feed every finalized turn to the assistant until shutdown."""
    if args.list_devices:
        list_devices()
        return

    api_key = os.environ.get("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise SystemExit("ASSEMBLYAI_API_KEY is not set.")

    detector = WakeWordDetector(
        phrases=tuple(args.wake_words or args.default_wake_words),
        threshold=args.wake_threshold,
    )
    speaker = Speaker(
        backend=args.tts_backend,
        device=args.speaker,
        voice=args.voice,
        words_per_minute=args.words_per_minute,
        piper_model=args.piper_model,
    )
    assistant = make_assistant(detector, speaker)

    device = resolve_device(args.device)
    if args.wav:
        sample_rate = wav_sample_rate(args.wav)
    else:
        sample_rate = args.sample_rate or pick_sample_rate(device)
    client, parameters = build_client(api_key, args, detector, sample_rate)

    def on_begin(_client: RealTimeTranscriber, event: BeginEvent) -> None:
        phrases = ", ".join(repr(phrase) for phrase in detector.keyterms())
        print(f"[session {event.id}] say {phrases} — Ctrl+C to stop\n", flush=True)

    def on_turn(_client: RealTimeTranscriber, event: TurnEvent) -> None:
        if not event.transcript:
            return
        if event.end_of_turn:
            print(f"\r\033[K{event.transcript}", flush=True)
            assistant.handle_turn(event.transcript)
        else:
            print(f"\r\033[K… {event.transcript}", end="", flush=True)

    def on_terminated(_client: RealTimeTranscriber, event: TerminationEvent) -> None:
        print(f"\n[session ended — {event.audio_duration_seconds}s of audio]", flush=True)

    def on_error(_client: RealTimeTranscriber, error: RealTimeError) -> None:
        print(f"[error] {error}", file=sys.stderr, flush=True)

    client.on(RealTimeEvents.Begin, on_begin)
    client.on(RealTimeEvents.Turn, on_turn)
    client.on(RealTimeEvents.Termination, on_terminated)
    client.on(RealTimeEvents.Error, on_error)

    signal.signal(signal.SIGINT, lambda *_: assistant.shutdown())
    signal.signal(signal.SIGTERM, lambda *_: assistant.shutdown())

    assistant.start()
    client.connect(parameters)
    try:
        if args.wav:
            client.stream(wav_chunks(args.wav, assistant.stop_event))
        else:
            stream = sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=int(sample_rate * BLOCK_MS / 1000),
                device=device,
                channels=1,
                dtype="int16",
                callback=assistant.audio_callback,
            )
            with stream:
                client.stream(assistant.audio_chunks())
    finally:
        client.disconnect(terminate=True)
        assistant.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument(
        "--no-follow-up",
        action="store_true",
        help="ignore a bare wake word instead of asking for the command",
    )
    parser.add_argument(
        "--respond-command",
        help="shell command answering a command on stdin, reply on stdout",
    )
    args = parser.parse_args()
    run(
        args,
        lambda detector, speaker: Assistant(
            detector=detector,
            speaker=speaker,
            responder=Responder(args.respond_command),
            follow_up=not args.no_follow_up,
        ),
    )


if __name__ == "__main__":
    main()
