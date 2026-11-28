import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer


TOKEN_DTYPE = np.dtype("<u2")
MAX_ID = int(np.iinfo(TOKEN_DTYPE).max)


def verify_file(path, total_tokens, first_text, first_length, tokenizer, end_id):
    if path.stat().st_size != total_tokens * TOKEN_DTYPE.itemsize:
        raise ValueError(f"Unexpected byte count in {path}")

    tokens = np.memmap(path, dtype=TOKEN_DTYPE, mode="r")
    first_ids = tokens[:first_length].tolist()
    if tokens[first_length] != end_id:
        raise ValueError(f"Missing first story boundary in {path}")
    if tokenizer.decode(first_ids, skip_special_tokens=False) != first_text:
        raise ValueError(f"First story failed the round-trip check in {path}")


def encode_split(source, tokenizer, end_id):
    destination = source.with_suffix(".bin")
    lengths = []
    with TemporaryDirectory(dir=destination.parent) as folder:
        temporary = Path(folder) / destination.name
        with source.open(encoding="utf-8") as stories, temporary.open("wb") as output:
            for line in stories:
                text = json.loads(line)["text"]
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                if not lengths:
                    first_text = text
                lengths.append(len(ids))
                ids.append(end_id)
                if min(ids) < 0 or max(ids) > MAX_ID:
                    raise ValueError(f"ID outside uint16 range in {source}, story {len(lengths)}")
                output.write(np.asarray(ids, dtype=TOKEN_DTYPE).tobytes())

        if not lengths:
            raise ValueError(f"No stories found in {source}")
        total_tokens = sum(lengths) + len(lengths)
        verify_file(temporary, total_tokens, first_text, lengths[0], tokenizer, end_id)
        if source.resolve() == Path("data/train_100k.jsonl").resolve():
            if len(lengths) != 100_000:
                raise ValueError("Expected exactly 100,000 training stories")
            prefix = Path("data/train.bin").read_bytes()
            with temporary.open("rb") as stream:
                if stream.read(len(prefix)) != prefix:
                    raise ValueError("Encoded data differs from the original training prefix")
        temporary.replace(destination)

    sizes = np.asarray(lengths)
    print(f"{destination}: {len(lengths):,} stories, {total_tokens:,} tokens including boundaries")
    print(f"Story length: mean {sizes.mean():.2f}, median {np.median(sizes):.2f}, "
          f"95th percentile {np.percentile(sizes, 95):.2f} tokens")
    print(f"Longer than 256 tokens: {np.mean(sizes > 256):.2%}")
    print(f"Verified {destination.stat().st_size:,} bytes and exact first-story round trip.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Encode just this JSONL file.")
    args = parser.parse_args()
    if args.input and args.input.suffix != ".jsonl":
        parser.error("--input must be a .jsonl file")
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    end_id = tokenizer.token_to_id("<|endoftext|>")
    if end_id is None:
        raise ValueError("Tokenizer is missing <|endoftext|>")
    tokenizer.encode_special_tokens = True
    if args.input:
        encode_split(args.input, tokenizer, end_id)
        return
    for split in ("train", "val"):
        encode_split(Path("data") / f"{split}.jsonl", tokenizer, end_id)


if __name__ == "__main__":
    main()
