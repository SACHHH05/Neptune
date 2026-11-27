import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset


def save_split(split, path, target):
    stories = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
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
        temp_path.replace(path)

    print(f"Saved {saved:,} stories to {path}", flush=True)


def main():
    data = Path("data")
    data.mkdir(exist_ok=True)
    save_split("train", data / "train.jsonl", 10_000)
    save_split("validation", data / "val.jsonl", 1_000)


if __name__ == "__main__":
    main()
