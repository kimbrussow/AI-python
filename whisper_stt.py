"""Offline speech-to-text for the Pi: energy-based endpointing + faster-whisper.

Whisper transcribes whole clips, not a live stream, so microphone audio is cut into
utterances first: speech starts when a block is clearly louder than the background
(the noise floor is tracked continuously) and ends after a short pause. Each utterance
is then transcribed on the CPU with a CTranslate2 int8 model — base.en takes well under
a second for a short command on a Raspberry Pi 5.
"""

import sys
import time
import wave
from collections import deque
from collections.abc import Iterable, Iterator

import numpy as np

WHISPER_RATE = 16000
BLOCK_MS = 50


def block_rms(block: bytes) -> float:
    samples = np.frombuffer(block, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


class UtteranceSegmenter:
    """Feed fixed-size int16 blocks; returns the raw audio of each finished utterance."""

    def __init__(
        self,
        block_ms: int = BLOCK_MS,
        speech_ratio: float = 3.0,
        min_rms: float = 200.0,
        silence_ms: int = 700,
        pre_roll_ms: int = 300,
        min_speech_ms: int = 250,
        max_utterance_s: float = 15.0,
    ) -> None:
        self.speech_ratio = speech_ratio
        self.min_rms = min_rms
        self.silence_blocks = max(1, silence_ms // block_ms)
        self.min_speech_blocks = max(1, min_speech_ms // block_ms)
        self.max_blocks = int(max_utterance_s * 1000 / block_ms)
        self.noise_floor: float | None = None
        self._pre_roll: deque[bytes] = deque(maxlen=max(1, pre_roll_ms // block_ms))
        self._utterance: list[bytes] = []
        self._speech_blocks = 0
        self._quiet_blocks = 0

    @property
    def threshold(self) -> float:
        return max(self.min_rms, (self.noise_floor or 0.0) * self.speech_ratio)

    def reset(self) -> None:
        """Forget an utterance in progress, e.g. when playback starts mid-sentence."""
        self._pre_roll.clear()
        self._utterance = []
        self._speech_blocks = 0
        self._quiet_blocks = 0

    def feed(self, block: bytes) -> bytes | None:
        rms = block_rms(block)
        if self.noise_floor is None:
            self.noise_floor = rms
        loud = rms > self.threshold
        # Falls quickly in quiet moments, rises slowly, so a sentence barely moves it
        # but a fan switched on is learned within a few seconds.
        rate = 0.3 if rms < self.noise_floor else 0.01
        self.noise_floor += rate * (rms - self.noise_floor)

        if not self._utterance:
            self._pre_roll.append(block)
            if loud:
                self._utterance = list(self._pre_roll)
                self._pre_roll.clear()
                self._speech_blocks = 1
                self._quiet_blocks = 0
            return None

        self._utterance.append(block)
        if loud:
            self._speech_blocks += 1
            self._quiet_blocks = 0
        else:
            self._quiet_blocks += 1
        if self._quiet_blocks >= self.silence_blocks or len(self._utterance) >= self.max_blocks:
            return self._finish()
        return None

    def flush(self) -> bytes | None:
        return self._finish() if self._utterance else None

    def _finish(self) -> bytes | None:
        audio = b"".join(self._utterance)
        enough = self._speech_blocks >= self.min_speech_blocks
        self.reset()
        return audio if enough else None


def to_whisper_audio(pcm: bytes, sample_rate: int) -> np.ndarray:
    """int16 PCM at any rate -> float32 in [-1, 1] at 16 kHz, as faster-whisper expects."""
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if sample_rate == WHISPER_RATE or audio.size == 0:
        return audio
    duration = audio.size / sample_rate
    target = np.linspace(0.0, duration, int(duration * WHISPER_RATE), endpoint=False)
    source = np.arange(audio.size) / sample_rate
    return np.interp(target, source, audio).astype(np.float32)


class WhisperTranscriber:
    def __init__(
        self,
        model: str = "base.en",
        compute_type: str = "int8",
        threads: int = 4,
        language: str = "en",
        prompt: str | None = None,
        beam_size: int = 1,
    ) -> None:
        from faster_whisper import WhisperModel  # heavy import, keep tests light

        print(f"[whisper] loading {model} ({compute_type}) …", flush=True)
        self.model = WhisperModel(model, device="cpu", compute_type=compute_type, cpu_threads=threads)
        self.language = language
        self.prompt = prompt
        self.beam_size = beam_size

    def transcribe(self, pcm: bytes, sample_rate: int) -> str:
        started = time.monotonic()
        segments, _info = self.model.transcribe(
            to_whisper_audio(pcm, sample_rate),
            language=self.language,
            beam_size=self.beam_size,
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
            vad_filter=True,
        )
        text = " ".join(
            segment.text.strip()
            for segment in segments
            # Whisper invents phrases ("Thank you.") on noise; drop what it isn't sure was speech.
            if not (segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0)
        ).strip()
        elapsed = time.monotonic() - started
        seconds = len(pcm) / 2 / sample_rate
        print(f"[whisper] {seconds:.1f}s of audio in {elapsed:.2f}s", file=sys.stderr, flush=True)
        return text


def wav_blocks(path: str, block_ms: int = BLOCK_MS, realtime: bool = True) -> tuple[int, Iterator[bytes]]:
    """(sample rate, blocks) of a 16-bit mono WAV, followed by a second of silence."""
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise SystemExit("WAV must be 16-bit mono PCM.")
        rate = wav.getframerate()
        data = wav.readframes(wav.getnframes()) + bytes(2 * rate)
    block = 2 * int(rate * block_ms / 1000)

    def blocks() -> Iterator[bytes]:
        for offset in range(0, len(data) - block + 1, block):
            yield data[offset : offset + block]
            if realtime:
                time.sleep(block_ms / 1000)

    return rate, blocks()


def utterances(blocks: Iterable[bytes], segmenter: UtteranceSegmenter) -> Iterator[bytes]:
    for block in blocks:
        audio = segmenter.feed(block)
        if audio:
            yield audio
    tail = segmenter.flush()
    if tail:
        yield tail

