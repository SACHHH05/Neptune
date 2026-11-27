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
