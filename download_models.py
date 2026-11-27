"""Download the two small OpenVINO models used by voice_notes.py (about 520 MB in total)."""

import sys

from huggingface_hub import snapshot_download

MODELS = ["OpenVINO/whisper-tiny-fp16-ov", "OpenVINO/Qwen3-0.6B-int4-ov"]

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "models"
    for repo_id in MODELS:
        path = snapshot_download(repo_id, local_dir=f"{target}/{repo_id.split('/')[1]}")
        print(f"downloaded {repo_id} -> {path}")
