"""Turn a recorded voice note into a transcript, a short summary and a list of action items.

Pipeline:
    WAV file -> 16 kHz mono float samples -> Whisper (speech to text) -> Qwen3 (summary)

Both models run locally on the CPU through OpenVINO GenAI. The audio and the text never leave your
machine, and OpenVINO's usage telemetry is switched off below.

Usage:
    python voice_notes.py samples/standup.wav
    python voice_notes.py samples/*.wav --models-dir ../models --vocab "Seaborn, pandas" --out notes.md
"""

from __future__ import annotations

import os

# OpenVINO sends anonymous usage telemetry by default. Opt out before openvino_genai is imported.
# On macOS this also stops the telemetry sender from re-running this whole script in a child process.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

import argparse
import json
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WHISPER_SAMPLE_RATE = 16_000  # Whisper models are trained on 16 kHz mono audio
MIN_SAMPLES = 1_600  # 0.1 s; shorter clips carry no speech and make the feature extractor fail

WHISPER_DIR = "whisper-tiny-fp16-ov"
LLM_DIR = "Qwen3-0.6B-int4-ov"

SYSTEM_PROMPT = (
    "Summarize the voice note. 'summary': one to three short facts from it. "
    "'action_items': only tasks the speaker explicitly says they will do or must do, including asking "
    "someone for something. An idea or a description is not a task: if there are no tasks, return an "
    "empty list. Use only facts from the transcript. Reply with JSON."
)

# Structured output: OpenVINO GenAI only lets the model produce text that matches this JSON schema,
# so even a small model can't drift away from the format.
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        "action_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "action_items"],
}


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file and return (samples as float32 in [-1, 1], sample rate).

    Stereo (or multi-channel) audio is averaged down to mono.
    """
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported, got {8 * wav.getsampwidth()}-bit")
        n_channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        # interleaved frames: [L0, R0, L1, R1, ...] -> one row per frame, then average the channels
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sample_rate


def resample(samples: np.ndarray, orig_rate: int, target_rate: int = WHISPER_SAMPLE_RATE) -> np.ndarray:
    """Resample with linear interpolation. Good enough for speech, and needs nothing beyond numpy."""
    if orig_rate == target_rate or len(samples) == 0:
        return samples.astype(np.float32)
    duration = len(samples) / orig_rate
    n_target = round(duration * target_rate)
    old_times = np.arange(len(samples)) / orig_rate
    new_times = np.arange(n_target) / target_rate
    return np.interp(new_times, old_times, samples).astype(np.float32)


def prepare_audio(path: str | Path) -> np.ndarray:
    """Load any 16-bit WAV and return what Whisper expects: 16 kHz mono float32."""
    samples, rate = load_wav(path)
    samples = resample(samples, rate)
    if len(samples) < MIN_SAMPLES:
        raise ValueError(
            f"{path}: audio is too short ({len(samples) / WHISPER_SAMPLE_RATE:.2f} s), need at least 0.1 s"
        )
    return samples


# ---------------------------------------------------------------------------
# LLM output cleanup
# ---------------------------------------------------------------------------

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Qwen3 always emits a <think>...</think> block (empty with /no_think). Remove it."""
    return _THINK_BLOCK.sub("", text).strip()


def parse_summary(text: str) -> tuple[list[str], list[str]]:
    """Turn the model's JSON reply into (summary points, action items)."""
    data = json.loads(strip_thinking(text))
    summary = [s.strip() for s in data.get("summary", []) if s.strip()]
    actions = [a.strip() for a in data.get("action_items", []) if a.strip()]
    return summary, actions


# ---------------------------------------------------------------------------
# The two models
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class VoiceNote:
    transcript: str
    segments: list[Segment]
    summary: list[str]
    action_items: list[str]
    seconds_audio: float
    seconds_transcribe: float
    seconds_summarize: float


class VoiceNoteSummarizer:
    def __init__(self, models_dir: str | Path, device: str = "CPU", vocab: str | None = None) -> None:
        import openvino_genai as ov_genai  # imported here so the helpers above can be tested without it

        self._genai = ov_genai
        self.vocab = vocab
        models_dir = Path(models_dir)
        self.whisper = ov_genai.WhisperPipeline(str(models_dir / WHISPER_DIR), device)
        self.llm = ov_genai.LLMPipeline(str(models_dir / LLM_DIR), device)

    def transcribe(self, samples: np.ndarray) -> tuple[str, list[Segment]]:
        options = {"return_timestamps": True}
        if self.vocab:
            # hotwords nudge Whisper towards words it would otherwise mishear ("C-Bon" -> "Seaborn")
            options["hotwords"] = self.vocab
        result = self.whisper.generate(samples.tolist(), **options)
        segments = [Segment(c.start_ts, c.end_ts, c.text.strip()) for c in (result.chunks or [])]
        return str(result).strip(), segments

    def summarize(self, transcript: str) -> tuple[list[str], list[str]]:
        history = self._genai.ChatHistory()
        history.append({"role": "system", "content": SYSTEM_PROMPT})
        # "/no_think" switches off Qwen3's reasoning mode, which is slow and not needed here
        history.append({"role": "user", "content": f"{transcript}\n/no_think"})

        config = self._genai.GenerationConfig()
        config.max_new_tokens = 300
        config.structured_output_config = self._genai.StructuredOutputConfig(json_schema=json.dumps(SUMMARY_SCHEMA))
        return parse_summary(str(self.llm.generate(history, config)))

    def process(self, path: str | Path) -> VoiceNote:
        samples = prepare_audio(path)

        t0 = time.perf_counter()
        transcript, segments = self.transcribe(samples)
        t1 = time.perf_counter()
        summary, actions = self.summarize(transcript) if transcript else (["(no speech detected)"], [])
        t2 = time.perf_counter()

        return VoiceNote(
            transcript=transcript,
            segments=segments,
            summary=summary,
            action_items=actions,
            seconds_audio=len(samples) / WHISPER_SAMPLE_RATE,
            seconds_transcribe=t1 - t0,
            seconds_summarize=t2 - t1,
        )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def to_markdown(note: VoiceNote, source: str) -> str:
    lines = [f"# Voice note: {source}", "", "## Summary", ""]
    lines += [f"- {point}" for point in note.summary]
    lines += ["", "## Action items", ""]
    lines += [f"- [ ] {item}" for item in note.action_items] or ["- None"]
    lines += ["", "## Transcript", ""]
    if note.segments:
        lines += [f"- `{format_timestamp(s.start)}` {s.text}" for s in note.segments]
    else:
        lines.append(note.transcript or "(empty)")
    timing = (
        f"_{note.seconds_audio:.1f} s of audio, transcribed in {note.seconds_transcribe:.1f} s, "
        f"summarized in {note.seconds_summarize:.1f} s (OpenVINO GenAI, CPU)._"
    )
    lines += ["", timing]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a voice note with Whisper + Qwen3 on OpenVINO.")
    parser.add_argument("audio", nargs="+", help="16-bit PCM WAV file(s)")
    parser.add_argument("--models-dir", default="models", help="folder that holds the two OpenVINO model folders")
    parser.add_argument("--device", default="CPU", help="OpenVINO device, e.g. CPU or GPU")
    parser.add_argument("--vocab", help='words Whisper should expect, e.g. "Seaborn, pandas, pull requests"')
    parser.add_argument("--out", help="write the markdown here instead of printing it")
    args = parser.parse_args(argv)

    summarizer = VoiceNoteSummarizer(args.models_dir, args.device, args.vocab)
    reports = []
    for path in args.audio:
        try:
            reports.append(to_markdown(summarizer.process(path), Path(path).name))
        except (ValueError, wave.Error) as err:  # json.JSONDecodeError is a ValueError too
            print(f"skipping {path}: {err}", file=sys.stderr)

    output = "\n---\n\n".join(reports)
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(output)
    return 0 if reports else 1


if __name__ == "__main__":
    sys.exit(main())
