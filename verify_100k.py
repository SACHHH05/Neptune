"""Verify the pinned nested TinyStories build and publish its manifest."""
import hashlib
import json
import platform
import struct
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from prepare_data import REVISION


def verify_prefix(original, expanded):
    with original.open("rb") as prefix, expanded.open("rb") as stream:
        while chunk := prefix.read(1024 * 1024):
            if stream.read(len(chunk)) != chunk:
                raise ValueError(f"Prefix mismatch: {original} and {expanded}")


def main():
    data = Path("data")
    source = data / "train_100k.jsonl"
    binary = source.with_suffix(".bin")
    tokenizer_path = Path("tokenizer/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.encode_special_tokens = True
    end_id = tokenizer.token_to_id("<|endoftext|>")
    if end_id is None:
        raise ValueError("Missing end-of-text token")

    original = data / "train.jsonl"
    with original.open("rb") as stream:
        if sum(1 for _ in stream) != 10_000:
            raise ValueError("Expected 10,000 JSONL prefix records")
    verify_prefix(original, source)
    verify_prefix(data / "train.bin", binary)

    stories = tokens = 0
    with source.open(encoding="utf-8") as stream, binary.open("rb") as encoded:
        for stories, line in enumerate(stream, start=1):
            record = json.loads(line)
            if set(record) != {"text"} or not isinstance(record["text"], str) or not record["text"].strip():
                raise ValueError(f"Invalid story {stories}")
            ids = tokenizer.encode(record["text"], add_special_tokens=False).ids
            if end_id in ids:
                raise ValueError(f"Interior boundary at story {stories}")
            ids.append(end_id)
            # Independent of NumPy: H rejects IDs outside uint16, < fixes byte order.
            expected = struct.pack(f"<{len(ids)}H", *ids)
            if encoded.read(len(expected)) != expected:
                raise ValueError(f"Binary differs from re-encoding at story {stories}")
            tokens += len(ids)
        if encoded.read(1) or stories != 100_000 or binary.stat().st_size != 2 * tokens:
            raise ValueError("Unexpected final count or binary size")

    files = {}
    for path in (source, binary, original, data / "train.bin", data / "val.jsonl",
                 data / "val.bin", tokenizer_path):
        with path.open("rb") as stream:
            files[str(path)] = {"bytes": path.stat().st_size,
                                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    versions = {pkg: version(pkg) for pkg in ("datasets", "huggingface-hub", "fsspec",
                                               "pyarrow", "numpy", "tokenizers")}
    manifest = {
        "dataset": "roneneldan/TinyStories", "revision": REVISION, "split": "train",
        "shuffle_seed": 42, "shuffle_buffer": 10_000, "selection": "first nonblank stories",
        "stories": stories, "verified_jsonl_prefix_records": 10_000,
        "verified_binary_prefix_bytes": (data / "train.bin").stat().st_size,
        "tokens_including_boundaries": tokens, "end_of_text_id": end_id,
        "boundary_count": stories, "dtype": "<u2", "python": platform.python_version(),
        "packages": versions, "files": files,
    }
    destination = data / "train_100k.manifest.json"
    with TemporaryDirectory(dir=data) as folder:
        temp = Path(folder) / destination.name
        temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temp.replace(destination)
    print(f"Verified {stories:,} stories, {tokens:,} tokens and both prefixes. Wrote {destination}.")


if __name__ == "__main__":
    main()
