"""Tests for the audio and text helpers. They don't need the models or OpenVINO."""

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_notes import (
    MIN_SAMPLES,
    WHISPER_SAMPLE_RATE,
    Segment,
    VoiceNote,
    format_timestamp,
    load_wav,
    parse_summary,
    prepare_audio,
    resample,
    strip_thinking,
    to_markdown,
)


def write_wav(path, samples, rate, channels=1):
    """Write float samples in [-1, 1] as a 16-bit PCM WAV. For stereo, pass shape (n, 2)."""
    pcm = (np.asarray(samples) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def tone(seconds, rate, freq=440.0):
    t = np.arange(int(seconds * rate)) / rate
    return 0.5 * np.sin(2 * np.pi * freq * t)


def test_load_wav_mono(tmp_path):
    path = tmp_path / "mono.wav"
    write_wav(path, tone(1.0, 16_000), 16_000)

    samples, rate = load_wav(path)

    assert rate == 16_000
    assert samples.dtype == np.float32
    assert len(samples) == 16_000
    assert np.abs(samples).max() <= 1.0


def test_load_wav_stereo_is_averaged_to_mono(tmp_path):
    left = np.full(100, 0.5)
    right = np.full(100, -0.5)
    path = tmp_path / "stereo.wav"
    write_wav(path, np.column_stack([left, right]), 16_000, channels=2)

    samples, _ = load_wav(path)

    assert len(samples) == 100
    np.testing.assert_allclose(samples, 0.0, atol=1e-4)


def test_load_wav_rejects_8_bit(tmp_path):
    path = tmp_path / "8bit.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(8_000)
        wav.writeframes(bytes(800))

    with pytest.raises(ValueError, match="16-bit"):
        load_wav(path)


@pytest.mark.parametrize("orig_rate", [8_000, 22_050, 44_100, 48_000])
def test_resample_keeps_duration_and_pitch(orig_rate):
    samples = tone(1.0, orig_rate, freq=440.0)

    out = resample(samples, orig_rate)

    assert len(out) == WHISPER_SAMPLE_RATE
    # the strongest frequency should still be 440 Hz after resampling
    spectrum = np.abs(np.fft.rfft(out))
    peak_hz = np.argmax(spectrum) * WHISPER_SAMPLE_RATE / len(out)
    assert abs(peak_hz - 440.0) < 2.0


def test_resample_same_rate_is_unchanged():
    samples = tone(0.5, WHISPER_SAMPLE_RATE)
    np.testing.assert_allclose(resample(samples, WHISPER_SAMPLE_RATE), samples, atol=1e-6)


def test_prepare_audio_converts_44k_stereo(tmp_path):
    path = tmp_path / "cd.wav"
    mono = tone(2.0, 44_100)
    write_wav(path, np.column_stack([mono, mono]), 44_100, channels=2)

    samples = prepare_audio(path)

    assert len(samples) == 2 * WHISPER_SAMPLE_RATE


def test_prepare_audio_rejects_too_short_clip(tmp_path):
    path = tmp_path / "blip.wav"
    write_wav(path, np.zeros(MIN_SAMPLES - 1), WHISPER_SAMPLE_RATE)

    with pytest.raises(ValueError, match="too short"):
        prepare_audio(path)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("<think>\n\n</think>\n\nSummary:\n- hi", "Summary:\n- hi"),
        ("<think>long\nreasoning</think>Answer", "Answer"),
        ("No think block at all", "No think block at all"),
    ],
)
def test_strip_thinking(raw, expected):
    assert strip_thinking(raw) == expected


@pytest.mark.parametrize("seconds, expected", [(0, "00:00"), (7.9, "00:07"), (65, "01:05"), (600, "10:00")])
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_parse_summary_strips_think_block_and_blanks():
    raw = '<think>\n\n</think>\n{"summary": ["Cleaned the data", " "], "action_items": ["Ask Arjun for access"]}'
    assert parse_summary(raw) == (["Cleaned the data"], ["Ask Arjun for access"])


def test_parse_summary_rejects_non_json():
    with pytest.raises(ValueError):
        parse_summary("Summary: not json")


def make_note(action_items):
    return VoiceNote(
        transcript="hello world",
        segments=[Segment(0.0, 1.5, "hello world")],
        summary=["Said hello"],
        action_items=action_items,
        seconds_audio=1.5,
        seconds_transcribe=0.1,
        seconds_summarize=0.2,
    )


def test_to_markdown_lists_action_items_as_checkboxes():
    md = to_markdown(make_note(["Send the chart"]), "note.wav")
    assert "# Voice note: note.wav" in md
    assert "- Said hello" in md
    assert "- [ ] Send the chart" in md
    assert "- `00:00` hello world" in md


def test_to_markdown_without_action_items():
    assert "## Action items\n\n- None" in to_markdown(make_note([]), "note.wav")
