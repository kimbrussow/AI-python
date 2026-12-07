import numpy as np

from whisper_stt import WHISPER_RATE, UtteranceSegmenter, to_whisper_audio, utterances

RATE = 16000
BLOCK = int(RATE * 0.05)


def tone(blocks, amplitude=8000):
    t = np.arange(BLOCK * blocks) / RATE
    samples = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    return [samples[i * BLOCK : (i + 1) * BLOCK].tobytes() for i in range(blocks)]


def hiss(blocks, amplitude=30):
    rng = np.random.default_rng(0)
    samples = rng.integers(-amplitude, amplitude, BLOCK * blocks).astype(np.int16)
    return [samples[i * BLOCK : (i + 1) * BLOCK].tobytes() for i in range(blocks)]


def test_speech_between_pauses_becomes_one_utterance():
    segmenter = UtteranceSegmenter()
    blocks = hiss(20) + tone(10) + hiss(20)
    found = list(utterances(blocks, segmenter))
    assert len(found) == 1
    # 300 ms pre-roll ending on the first loud block, the rest of the tone, the 700 ms pause.
    assert len(found[0]) == 2 * BLOCK * (6 + 9 + 14)


def test_two_commands_separated_by_a_pause_are_split():
    segmenter = UtteranceSegmenter()
    blocks = hiss(10) + tone(8) + hiss(20) + tone(8) + hiss(20)
    assert len(list(utterances(blocks, segmenter))) == 2


def test_background_noise_alone_is_never_an_utterance():
    assert list(utterances(hiss(200), UtteranceSegmenter())) == []


def test_clicks_shorter_than_min_speech_are_dropped():
    blocks = hiss(10) + tone(2) + hiss(20)
    assert list(utterances(blocks, UtteranceSegmenter(min_speech_ms=250))) == []


def test_long_speech_is_cut_at_max_length():
    segmenter = UtteranceSegmenter(max_utterance_s=1.0)
    found = list(utterances(hiss(5) + tone(50), segmenter))
    assert len(found) >= 2


def test_speech_still_in_progress_is_flushed_at_the_end():
    found = list(utterances(hiss(10) + tone(10), UtteranceSegmenter()))
    assert len(found) == 1


def test_noise_floor_adapts_to_a_louder_room():
    segmenter = UtteranceSegmenter(min_rms=10)
    for block in hiss(100, amplitude=1500):
        segmenter.feed(block)
    assert segmenter.threshold > 1500


def test_to_whisper_audio_resamples_to_16k_float():
    pcm = (np.ones(48000, dtype=np.int16) * 16384).tobytes()
    audio = to_whisper_audio(pcm, 48000)
    assert audio.dtype == np.float32
    assert audio.size == WHISPER_RATE
    assert np.allclose(audio, 0.5)


def test_to_whisper_audio_keeps_16k_untouched():
    pcm = np.arange(-100, 100, dtype=np.int16).tobytes()
    assert to_whisper_audio(pcm, WHISPER_RATE).size == 200
