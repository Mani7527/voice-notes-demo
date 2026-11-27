# Voice notes → summary and action items, fully on your laptop

A small command-line tool that takes a recorded voice note and gives you a markdown note with a short
summary, a checklist of action items and a timestamped transcript.

```
WAV file ──► 16 kHz mono ──► Whisper (speech → text) ──► Qwen3 (text → JSON summary) ──► markdown
             numpy            OpenVINO GenAI              OpenVINO GenAI + JSON schema
```

Both models run locally on the CPU with [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai),
so the audio never leaves your machine. On an Apple Silicon laptop, a 20-second note takes about
0.5 s to transcribe and 3–5 s to summarize.

## Example

Input: [`standup.wav`](make_samples.sh), a 21-second spoken stand-up update. Output (from
[`samples/notes.md`](samples/notes.md)):

```markdown
## Summary
- I finished clean in the sales data set and removed about 2000 duplicate rows.
- I will build the monthly revenue chart in Seaborn and send it to Priya before lunch.
- I need read access to the marketing database and will ask Arjun for that this afternoon.

## Action items
- [ ] I will build the monthly revenue chart in Seaborn and send it to Priya before lunch.
- [ ] I need read access to the marketing database and will ask Arjun for that this afternoon.
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_models.py          # about 520 MB, into ./models
./make_samples.sh                            # macOS only: makes three sample WAV files
```

## Usage

```bash
.venv/bin/python voice_notes.py samples/standup.wav
.venv/bin/python voice_notes.py samples/*.wav --vocab "Seaborn, pandas, pull requests" --out notes.md
```

| Option | What it does |
|---|---|
| `--vocab` | Words Whisper should expect. Passed as Whisper `hotwords`. |
| `--models-dir` | Folder holding the two model folders (default `models`). |
| `--device` | OpenVINO device, e.g. `CPU` or `GPU` (default `CPU`). |
| `--out` | Write the markdown to a file instead of printing it. |

Input must be 16-bit PCM WAV. Any sample rate and any number of channels work: the tool converts to
the 16 kHz mono that Whisper expects.

## How it works, and what I learned

1. **Audio has to match the model.** Whisper was trained on 16 kHz mono audio. Feeding it 44.1 kHz
   stereo samples gives nonsense ("ah, ah, ah…"), and nothing warns you. `prepare_audio()` averages
   the channels and resamples with `numpy.interp`.
2. **Vocabulary hints fix mishearings.** Whisper-tiny heard "Seaborn" as "C-Bon" and "pull requests"
   as "Bull requests". Passing those words as `hotwords` fixes both. Adding a common word like "idea"
   made it worse (Whisper dropped the word), so keep the list to rare names and terms.
3. **Structured output beats prompt engineering for small models.** Asking Qwen3-0.6B for a format
   in the prompt alone gave inconsistent output and invented facts. With
   `StructuredOutputConfig(json_schema=...)`, OpenVINO GenAI only lets the model produce tokens that
   fit the JSON schema, so the output always parses.
4. **The prompt still matters for content.** Without "an idea is not a task, return an empty list",
   the model invented action items for a note that had none.
5. **Qwen3 thinks out loud.** Its replies start with a `<think>…</think>` block. `/no_think` in the
   prompt keeps it empty, and `strip_thinking()` removes it.
6. **OpenVINO telemetry is on by default.** The tool sets `OPENVINO_TELEMETRY_OPTOUT=1` before
   importing OpenVINO. On macOS, the telemetry sender also starts a child process that re-runs the
   whole script unless it has an `if __name__ == "__main__":` guard.

## Limitations

- Whisper-tiny still mishears some words ("north to self" for "note to self"). A bigger Whisper
  model, e.g. `OpenVINO/whisper-base-fp16-ov`, is more accurate but slower.
- Qwen3-0.6B sometimes repeats a summary point or copies sentences word for word. A larger model,
  e.g. `OpenVINO/Qwen3-1.7B-int4-ov`, gives better summaries.
- Long recordings are transcribed fine, but very long transcripts may not fit the LLM's context.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests cover the audio loading, resampling, JSON parsing and markdown output. They don't need the
models.
