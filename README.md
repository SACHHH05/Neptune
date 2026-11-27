# Neptune
Built by Sachiin Megarajan with Codex as a coding and learning assistant.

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

## Encode the dataset

From the project root, run

```sh
.venv/bin/python encode_data.py
```

The encoder loads the saved tokenizer and processes each JSONL split in order, one story at a time. It writes a headerless sequence of little-endian unsigned 16-bit token IDs (NumPy dtype `<u2`) to `data/train.bin` and `data/val.bin`. Each story ends with one explicitly appended `<|endoftext|>` ID (0). Each ID is checked before conversion.

| Split | Stories | Total tokens | Mean length | Median length | 95th percentile | Over 256 tokens | File size (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 10,000 | 2,229,563 | 221.96 | 193 | 451 | 18.43% | 4,459,126 |
| Validation | 1,000 | 212,740 | 211.74 | 191 | 400.65 | 15.90% | 425,480 |

Total tokens include the boundary IDs. Story-length statistics exclude them and use linear interpolation for the 95th percentile. Before renaming each temporary file, the encoder verified its size was exactly two bytes per token and used a read-only NumPy memmap to recover the first story, check its boundary, and compare its decoded text with the original JSONL text.

## Sample a training batch

```sh
.venv/bin/python batches.py
```

The demo opens both binary splits as read-only memory maps and uses seed 42 to sample eight training windows. Each window contains 257 consecutive tokens. The first 256 form the input and the last 256 form its next-token targets. The script previews the first eight IDs of each and checks the shift across the whole batch.

## Embed a training batch

```sh
.venv/bin/python model.py
```

For each token, Neptune adds two vectors. One is looked up by token ID and the other by position in the sequence. The output shape `(8, 256, 256)` means **8 sequences** in the batch, **256 token positions** per sequence, and **256 numbers** representing the token at each position. Shorter sequences use fewer positions and keep the same vector size.

The demo uses MPS when available and otherwise runs on the CPU.

## Inspect one causal attention head

The same `.venv/bin/python model.py` demo takes the first four token positions from one sampled sequence. Each row of its attention matrix belongs to one position. Each column shows how much that position uses the value vector of another token. For example, the second token can use the first and second tokens, while the third and fourth are still in its future.

The head compares queries with keys and divides the scores by the square root of 64. Before softmax, a causal mask sets each future score to negative infinity. Softmax turns those scores into zeros and gives each row a total weight of one. The head uses these weights to average the 64-dimensional value vectors available at each position.

## Combine four attention heads

Run `.venv/bin/python model.py` to see four independent causal heads read the same embedded batch. Each head produces 64 values per position. Joining them end to end gives 256 values, and a learned linear projection mixes those values at each position. The input, joined heads, and final output all have shape `(8, 256, 256)`.

The demo checks that all outputs are finite. It then changes the last 128 token IDs in every sequence and checks that the first 128 outputs still match. Each head masks future positions, and the projection mixes only values from the same position.

## Apply the feed-forward network

The feed-forward network takes the 256 values that attention produced for each token, expands them to 1,024 values, applies the nonlinear GELU activation, and projects them back to 256. Every position uses the same weights and is processed independently. Run `.venv/bin/python model.py` to see the input and output shapes and check that changing one token’s input affects only its own output.

## Run one Transformer block

The block updates each token vector twice. Each step normalizes the 256 features of each token before computing an update.

1. `x = x + attention(norm1(x))`. Attention reads the normalized vectors and gathers context from the current and earlier tokens. Add that context to the original vectors.
2. `x = x + feed_forward(norm2(x))`. A second, independent layer normalizes the updated vectors. The feed-forward network computes a change for each token, which is added to its vector from step 1.

These residual additions keep a direct path for the incoming features. Each update has the same shape as its input so that every value is added to the corresponding feature of the same token and batch item. Run `.venv/bin/python model.py` to check the shape, finite outputs, and causal behavior on a four-token sequence and a full batch.

## Run the complete language model

`NeptuneModel` adds token and position embeddings, passes the 256-dimensional vectors through four independent Transformer blocks in sequence, then applies a final layer normalization and a linear vocabulary projection. It accepts sequences of up to 256 tokens. At each position it returns 4,096 logits, one raw score for each possible next vocabulary token.

Use `logits = model(inputs)` for scores alone. With `logits, loss = model(inputs, targets)`, cross-entropy uses the raw scores and the next-token targets supplied by the batch sampler. The scalar loss averages over all positions in the batch.

Running `.venv/bin/python model.py` on CPU with seed 42 gave input and target shapes of `(2, 16)`, logits of shape `(2, 16, 4096)`, **5,323,264 trainable parameters**, and an initial loss of **8.473360**. All logits and the loss were finite. In evaluation mode, changing the last eight input IDs in both sequences preserved the first eight positions’ logits within numerical tolerance.
