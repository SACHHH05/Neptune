# Neptune

Neptune is a learning project to build a small Transformer language model from scratch.

## Inspect TinyStories

From the project root, run the script with the existing virtual environment:

```sh
.venv/bin/python inspect_data.py
```

The script streams the TinyStories training split from Hugging Face and prints the first three stories. It requires an internet connection and reads data as needed without downloading the full dataset.

## Prepare the story files

Run this command from the project root with an internet connection.

```sh
.venv/bin/python prepare_data.py
```

The script saves 10,000 stories from the official training split to `data/train.jsonl` and 1,000 from the official validation split to `data/val.jsonl`. Training stories will be used to update the model's weights. Validation stories are held out to measure how well the model predicts text it did not train on.

Each stream is shuffled separately with seed 42. The shuffle draws from a rolling buffer of 10,000 stories and refills it as the stream advances. This limits which stories can be selected at each step, so the result is not a uniform random sample of the entire split.

Each UTF-8 JSONL line contains one story in a `text` field. Blank stories are skipped, and the original text of each saved story is preserved.

### Known shutdown issue

The first preparation run wrote both files. Validation confirmed 10,000 training stories and 1,000 validation stories. The process hung during shutdown and was terminated with `SIGTERM` (exit status 143).

## Train the tokenizer

From the project root, run

```sh
.venv/bin/python train_tokenizer.py
```

The tokenizer learns common sequences of bytes from the 10,000 stories in `data/train.jsonl`. Validation stories stay held out. All 256 byte symbols are available, so even unfamiliar Unicode characters can be encoded through their UTF-8 bytes. Text is used as written, preserving case, punctuation, and whitespace.

The saved `tokenizer/tokenizer.json` contains the vocabulary and BPE merge rules. Reloading it gave **4,096 tokens**, including `<|endoftext|>` at **ID 0**. This token is reserved for a later step. Encoding a story leaves its boundaries as written.

The example sentence encoded to 21 pieces and decoded exactly. The newline and repeated-space example and the multilingual example with emoji also passed exact round-trip checks. In the printed pieces, `ĠI` represents a space followed by `I`. ByteLevel uses visible symbols such as `Ġ` for a space byte and `Ċ` for a newline byte. Its decoder restores the original text.
