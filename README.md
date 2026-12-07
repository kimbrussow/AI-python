# Raspberry Pi 5 + USB mic → AssemblyAI live speech-to-text

Streams 16-bit PCM audio from a USB microphone straight to AssemblyAI's
Universal-Streaming WebSocket API and prints text as you speak.

Two entrypoints:

| Script | What it does |
| --- | --- |
| `transcribe_mic.py` | prints live transcription of everything it hears |
| `voice_assistant.py` | waits for a wake word, then answers out loud on a USB speaker |
| `spyder.py` | offline (faster-whisper): "hey spyder" → "Yes master", movement commands in threads |

## 1. Install

```bash
chmod +x setup.sh
./setup.sh
```

This installs PortAudio (`libportaudio2`, needed by `sounddevice`) and `espeak-ng`
(text-to-speech), creates a venv, and installs the `assemblyai` + `sounddevice`
packages.

## 2. API key

Get a key from https://www.assemblyai.com/dashboard/home, then:

```bash
echo 'export ASSEMBLYAI_API_KEY=<your-key>' >> ~/.bashrc
source ~/.bashrc
```

## 3. Find the mic

```bash
arecord -l                                       # ALSA card/device numbers
./.venv/bin/python transcribe_mic.py --list-devices
```

## 4. Run

```bash
./.venv/bin/python transcribe_mic.py --device USB
```

Partial results update in place on one line (`… hello wor`), finalized turns print
on their own line. Ctrl+C ends the session cleanly (important: AssemblyAI bills
streaming per second of open connection, not per second of audio).

Useful flags:

| Flag | Purpose |
| --- | --- |
| `--device 2` / `--device USB` | pick input by index or name substring |
| `--sample-rate 48000` | force a rate if auto-detection picks a bad one |
| `--keyterms GPIO Raspberry` | bias recognition toward domain words |
| `--save transcript.txt` | append timestamped final turns to a file |
| `--speech-model universal-streaming-multilingual --language-code de` | non-English |
| `--wav sample.wav` | smoke-test the API/network with a 16-bit mono WAV, no mic needed |

## 5. Wake word + spoken replies

```bash
./.venv/bin/python voice_assistant.py --device USB --speaker USB
```

Say `hey pi, what time is it` — or just `hey pi`, wait for “Yes?”, then speak the
command. `hey pi, goodbye` ends the session.

The wake word is matched on the text AssemblyAI returns, not on raw audio, so there is
no second model to run on the Pi. Matching tolerates one letter per word, because
short names come back spelled inconsistently (`hey pie`, `hey py`). The microphone is
ignored while a reply is playing, so the assistant never answers itself.

| Flag | Purpose |
| --- | --- |
| `--speaker USB` / `--speaker 1` | output device by name substring or index |
| `--wake-word 'hey computer'` | change the phrase; repeat the flag for several |
| `--wake-threshold 1.0` | require the wake phrase to be transcribed exactly |
| `--no-follow-up` | ignore a bare wake word instead of asking for the command |
| `--respond-command ./answer.sh` | own reply logic: command text on stdin, reply on stdout |
| `--tts-backend piper --piper-model en_US-amy-medium.onnx` | neural voice instead of espeak-ng |
| `--voice en-gb --words-per-minute 150` | espeak-ng voice and pace |

Without `--respond-command` the assistant answers the time and date and otherwise
echoes what it heard. Any executable works as the brain — for example an LLM call:

```bash
#!/usr/bin/env bash
# answer.sh — stdin is what the user said, stdout is what the Pi says back
read -r command
curl -s https://api.example.com/chat -d "{\"prompt\":\"$command\"}" | jq -r .reply
```

Speaker check on its own, no microphone or API key needed:

```bash
./.venv/bin/python tts.py --speaker USB "Raspberry Pi audio is working"
```

## 6. "Hey spyder" movement commands

```bash
./.venv/bin/python spyder.py --device USB --speaker USB
```

| Say | Result |
| --- | --- |
| `hey spyder` | speaker answers "Yes master"; commands are accepted from now on |
| `sit`, `stop`, `stand`, `turn left`, `turn right`, `walk` | starts that command's thread |
| `end sit`, `end walk`, … (`end` + any command) | stops that command's thread |
| `goodbye` | stops every thread and exits |

Each command runs in its own thread, so several can run at once (`walk` + `turn left`),
and saying a running command again does not start a second copy. After the wake word the
assistant stays awake, so `end walk` does not need another `hey spyder`; `hey spyder walk`
in one breath also works.

What each command physically does lives in `spyder_actions.py` — replace the bodies with
your servo or motor code. Every action receives a `threading.Event` that is set on
`end <command>`; loop with `while not stop.wait(seconds):` so the thread exits promptly.

Speech recognition runs on the Pi with [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
— no API key or internet needed after `setup.sh` has downloaded the model. Whisper
transcribes clips rather than a live stream, so the mic audio is cut into utterances at
each ~0.7 s pause and every utterance is transcribed on its own.

| Flag | Purpose |
| --- | --- |
| `--model tiny.en` / `base.en` / `small.en` | speed vs accuracy (default `base.en`) |
| `--silence-ms 500` | shorter pause ends a command sooner |
| `--speech-ratio 4` / `--min-rms 400` | less sensitive in a noisy room (more if commands are missed) |
| `--wav file.wav` | 16-bit mono recording instead of the mic, to try the flow without hardware |
| `--speaker`, `--tts-backend`, `--voice`, … | same as `voice_assistant.py` |


```bash
./.venv/bin/python -m pytest tests
./.venv/bin/ruff check .
```

Wake-word matching, the reply handlers and the audio muting logic are covered without
hardware or network access.

## Pi-specific notes

- **Sample rate**: the script tries 16 kHz first and falls back to 48/44.1 kHz if the
  mic doesn't support it, then tells AssemblyAI the rate actually used. No resampling,
  so there's no quality loss or CPU cost.
- **Make the USB mic the default** (optional) — create `~/.asoundrc` with card N from
  `arecord -l`:
  ```
  pcm.!default { type asym capture.pcm "hw:N,0" }
  ```
- **Input too quiet**: `alsamixer` → F6 (pick the USB device) → F4 (capture) → raise gain.
- **No sound from the speaker**: `aplay -l` lists playback devices; `speaker-test -c2 -twav`
  verifies the default. Pass the USB device by name with `--speaker USB`, or make it the
  default by adding `playback.pcm "hw:M,0"` to the `pcm.!default` block in `~/.asoundrc`.
- **Assistant hears itself**: keep the speaker off the mic's desk, or lower the volume with
  `alsamixer` → F6 → F3 — capture is muted during playback, but a loud room still echoes
  into the next turn.
- **Overflow warnings** (`input overflow`): raise `BLOCK_MS` in the script to 100.
- **Headless/boot autostart** — `/etc/systemd/system/stt.service`:
  ```ini
  [Unit]
  Description=AssemblyAI live transcription
  After=network-online.target sound.target

  [Service]
  User=pi
  WorkingDirectory=/home/pi/pi5-assemblyai-stt
  Environment=ASSEMBLYAI_API_KEY=<your-key>
  ExecStart=/home/pi/pi5-assemblyai-stt/.venv/bin/python voice_assistant.py --device USB --speaker USB
  Restart=always

  [Install]
  WantedBy=multi-user.target
  ```
  Then `sudo systemctl enable --now stt`.
- **Network**: streaming needs a stable outbound WSS connection to
  `streaming.assemblyai.com`; prefer Ethernet or 5 GHz Wi-Fi. A Pi 5 uses <5% CPU for
  capture since all recognition happens server-side.
