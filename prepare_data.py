import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset
from pyarrow.dataset import ParquetFragmentScanOptions


REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"


def save_split(split, path, target, revision=REVISION):
    nested = path.resolve() == Path("data/train_100k.jsonl").resolve()
    if nested and (split, target, revision) != ("train", 100_000, REVISION):
        raise ValueError("The 100k build requires the pinned train split and 100,000 stories")
    # Avoid background Parquet pre-buffer reads surviving early stream termination.
    stories = load_dataset(
        "roneneldan/TinyStories", split=split, streaming=True, revision=revision,
        fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False),
    )
    # The shuffle picks from a rolling buffer as the stream is read.
    stories = stories.shuffle(seed=42, buffer_size=10_000)
    saved = 0

    # Replace the output only after the requested number of stories is ready.
    with TemporaryDirectory(dir=path.parent) as folder:
        temp_path = Path(folder) / path.name
        with temp_path.open("w", encoding="utf-8") as output:
            for story in stories:
                text = story["text"]
                if not text or not text.strip():
                    continue

                # Check whitespace above, but write the original text.
                output.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                saved += 1
                if saved == target:
                    break

        if saved < target:
            raise ValueError(f"Found only {saved} nonempty stories in {split}")
        if nested:
            with Path("data/train.jsonl").open("rb") as original, temp_path.open("rb") as new:
                count = 0
                for count, line in enumerate(original, start=1):
                    if new.readline() != line:
                        raise ValueError(f"Training prefix differs at story {count}")
                if count != 10_000:
                    raise ValueError(f"Expected 10,000 prefix records, found {count}")
        temp_path.replace(path)

    print(f"Saved {saved:,} stories to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if any(value is not None for value in (args.split, args.count, args.output)):
        if not args.split or not args.count or args.count < 1 or not args.output:
            parser.error("supply --split, a positive --count, and --output together")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_split(args.split, args.output, args.count, args.revision)
        return

    data = Path("data")
    data.mkdir(exist_ok=True)
    save_split("train", data / "train.jsonl", 10_000, args.revision)
    save_split("validation", data / "val.jsonl", 1_000, args.revision)


if __name__ == "__main__":
    main()
