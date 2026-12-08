"""Fetch the exact upstream MIRT module and optionally the BERT encoder for refitting."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
REV = "e8f258ced4ec3c40d795403603acd8c1cdfb994d"
DIGEST = "58883f95f5654e941663c5b651e17c172fd198e94bae4e7c252f73b136bf4758"
BERT = "86b5e0934494bd15c9632b12f734a8a67f723594"


def fetch(encoder):
    VENDOR.mkdir(exist_ok=True)
    address = f"https://raw.githubusercontent.com/Mercidaiha/IRT-Router/{REV}/router/MIRT.py"
    with urlopen(address) as source:
        data = source.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("MIRT module checksum mismatch")
    (VENDOR / "author_mirt.py").write_bytes(data)
    if encoder:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="google-bert/bert-base-uncased",revision=BERT,local_dir=str(VENDOR/"bert"),
                          allow_patterns=["config.json","tokenizer*.json","vocab.txt","model.safetensors","special_tokens_map.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder",action="store_true")
    fetch(parser.parse_args().encoder)
