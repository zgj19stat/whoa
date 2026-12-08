"""Install the hash-verified WHOA release records."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/zgj19stat/whoa/releases/download/v1.3.0/"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def install(local=None):
    files = json.loads((ROOT / "results/records_manifest.json").read_text())
    digests = [(line.split()[1], line.split()[0]) for line in (ROOT / "MANIFEST.sha256").read_text().splitlines()]
    dest = ROOT / "records"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        seen = set()
        for name, expected in digests:
            archive = local / name if local else staging / name
            if local is None:
                print(f"Downloading {name}", flush=True)
                with urlopen(URL + name) as response, archive.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            if digest(archive) != expected:
                raise ValueError(f"Asset checksum mismatch: {name}")
            with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as process:
                with tarfile.open(fileobj=process.stdout, mode="r|") as reader:
                    for member in reader:
                        if member.name not in files or member.name in seen or not member.isfile():
                            raise ValueError(f"Unexpected archive member: {member.name}")
                        key = Path(member.name)
                        if key.is_absolute() or ".." in key.parts:
                            raise ValueError(f"Invalid archive path: {key}")
                        path = staging / key
                        path.parent.mkdir(exist_ok=True, parents=True)
                        with reader.extractfile(member) as source, path.open("xb") as output:
                            shutil.copyfileobj(source, output)
                        if digest(path) != files[member.name]:
                            raise ValueError(f"Record checksum mismatch: {key}")
                        seen.add(member.name)
                process.stdout.read()
                if process.wait():
                    raise ValueError(f"Decompression failed: {name}")
        if seen != files.keys():
            raise ValueError("The archives are incomplete.")
        for key in sorted(seen):
            target = dest / key
            target.parent.mkdir(exist_ok=True, parents=True)
            (staging / key).replace(target)
    print(f"Verified and installed {len(files)} record files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Read the archives from this local directory.")
    install(parser.parse_args().from_dir)
