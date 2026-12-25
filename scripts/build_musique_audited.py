"""Reconstruct the frozen inputs and scoring keys from the official MuSiQue-Full files."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/musique_audited"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def build(source, output):
    locks = json.loads((DATA / "source_lock.json").read_text())
    hashes = {name:digest for digest,name in (line.split() for line in (DATA / "rebuild.sha256").read_text().splitlines())}
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, TemporaryDirectory(dir=output) as tmp:
        files = {}
        for name, expected in locks["files"].items():
            path = source / name
            if sha(path) != expected:
                raise ValueError(f"Official file digest mismatch: {name}")
            files[name] = stack.enter_context(path.open("rb"))
        for split in ("profiling", "evaluation"):
            pairs = {r["pair"]: r for r in rows(DATA / f"{split}_pairs.jsonl")}
            order = rows(DATA / f"{split}_order.jsonl")
            with (Path(tmp)/f"{split}_inputs.jsonl").open("w",encoding="utf-8") as inputs, (Path(tmp)/f"{split}_keys.jsonl").open("w",encoding="utf-8") as keys:
                for entry in order:
                    pair = pairs[entry["pair"]]
                    side = entry["side"]
                    file = files[f"musique_full_v1.0_{pair['source']}.jsonl"]
                    file.seek(pair["offsets"][side])
                    row = json.loads(file.readline())
                    if row["id"] != pair["pair"] or row["answerable"] != (side == "A"):
                        raise ValueError(f"Offset mismatch in {entry}")
                    paragraphs = "\n".join(f"Paragraph {i}: {p['title']}\n{p['paragraph_text']}" for i,p in enumerate(row["paragraphs"],1))
                    text = f"Passages:\n{paragraphs}\n\nQuestion: {row['question']}"
                    inputs.write(line(dict(record_id=entry["record_id"],text=text)))
                    aliases = list(dict.fromkeys(row["answer_aliases"] + pair.get("accepted_reference_answers",[]))) if side == "A" else []
                    keys.write(line(dict(pair=pair["pair"],family=pair["family"],hops=pair["hops"],record_id=entry["record_id"],
                                         side=side,question=row["question"],reference=row["answer"] if side=="A" else None,aliases=aliases)))
        for name, expected in hashes.items():
            if sha(Path(tmp)/name) != expected:
                raise ValueError(f"Reconstructed file digest mismatch: {name}")
        for name in hashes:
            (Path(tmp)/name).replace(output/name)
    print("Verified 3,300 official offsets and four byte-identical model-input and scoring files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_dir", type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"materials")
    args=parser.parse_args()
    build(args.official_dir,args.output)
