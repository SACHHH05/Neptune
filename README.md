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

## Train the 100-step pilot

Run `.venv/bin/python train.py` from the project root. Each run starts a fresh NeptuneModel on MPS with CPU fallback. PyTorch and the separate NumPy training and validation generators use seed 42. Each of the 100 AdamW updates uses eight random training windows of 256 tokens (204,800 next-token targets across the pilot). The learning rate is fixed at 0.0003, with AdamW betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, and a maximum gradient norm of 1.0.

Validation averages loss across the same four held-out batches (8,192 targets) before training and after every 25 updates. The script stops on a non-finite loss and saves the weights, step, and loss of the best validation measurement to `checkpoints/best.pt`.

The MPS pilot finished in **5.41 seconds**. Validation loss at steps 0, 25, 50, 75, and 100 was **8.509516**, **6.246758**, **5.724943**, **5.416374**, and **5.211783**, respectively. The best checkpoint came from step 100.

| Step | Training batch loss | Elapsed seconds |
| ---: | ---: | ---: |
| 10 | 7.222436 | 3.04 |
| 20 | 6.560520 | 3.29 |
| 30 | 6.088209 | 3.59 |
| 40 | 5.935626 | 3.82 |
| 50 | 5.622140 | 4.06 |
| 60 | 5.532213 | 4.36 |
| 70 | 5.446037 | 4.59 |
| 80 | 5.358507 | 4.88 |
| 90 | 5.285094 | 5.11 |
| 100 | 5.123988 | 5.34 |

## Generate from the pilot checkpoint

Run these commands from the project root with the local `checkpoints/best.pt` and the saved tokenizer. These samples used the step 100 checkpoint on MPS. Each command resets the seed to 42 and samples up to 40 new tokens at temperature 0.8. At each step the model reads the latest 256 tokens of context. Sampling stops when it draws `<|endoftext|>` or reaches the token limit.

```sh
.venv/bin/python generate.py --prompt "Once upon a time" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
Once upon a time, verysakes. He was a painting un were on the never Lily tried Daddy was a kids the newspaper mom
But really.


The you and said, but the fire,!
```

```sh
.venv/bin/python generate.py --prompt "Lily found a key" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
Lily found a key eat. Theakes. He was a but the cold on the never the tried Daddy was a kids the newspaper mom
But really.


The you and said, but the fire,!
```

```sh
.venv/bin/python generate.py --prompt "The little fox" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
The little fox. She hadakes a sn to be at the cold on the never the tried Daddy was a kids and but mom




 impress. She was so standing little girl was a little girl
```

The pilot produces familiar story fragments such as “He was a” and “little girl” and uses sentence punctuation. It also joins pieces into malformed words like “verysakes” and loses track of the subject. The key never plays a role in the second continuation. With the same seed, the first two prompts produce identical closing lines.

## Continue from the pilot checkpoint

The continuation started from the step-100 model weights in `checkpoints/best.pt`. That pilot checkpoint had no optimizer state, so AdamW started fresh. Its moments and internal step counter began at zero. Run from the project root:

```sh
set -o pipefail
.venv/bin/python train.py --resume checkpoints/best.pt --steps 1000 | tee checkpoints/extended.log
```

The MPS run completed 1,000 additional updates (2,048,000 training targets) in 25.93 seconds. Batch size, context length, learning rate, and gradient clipping matched the pilot. The continuation used PyTorch seed 42, NumPy training seed 43, and a separate validation seed of 44. The 16 validation batches were sampled once and reused for all measurements (32,768 target positions per evaluation). Training batch losses and elapsed time were logged every 10 steps.

| Total step | Training batch loss | Sampled validation loss (16 fixed batches) | Elapsed seconds at validation |
| ---: | ---: | ---: | ---: |
| 100 | — | 5.232874 | 0.93 |
| 200 | 4.459042 | 4.761078 | 3.43 |
| 300 | 4.539418 | 4.536880 | 5.92 |
| 400 | 4.173836 | 4.392444 | 8.41 |
| 500 | 4.167492 | 4.277134 | 10.90 |
| 600 | 4.119591 | 4.165522 | 13.38 |
| 700 | 4.131229 | 4.080068 | 15.88 |
| 800 | 4.029799 | 3.988914 | 18.37 |
| 900 | 3.735644 | 3.913376 | 20.84 |
| 1000 | 3.990510 | 3.853509 | 23.33 |
| 1100 | 3.633915 | 3.792907 | 25.82 |

The pilot originally scored 5.211783 on four validation batches. On the new fixed set, the same weights scored 5.232874 before training. The best score was 3.792907 at step 1,100, a decrease of 1.439967 on the same windows. This estimate covers a fixed sample of the validation split, with potentially overlapping windows.

The original checkpoint remains at `checkpoints/best.pt`. The new best is `checkpoints/extended_best.pt`. To continue from it later, pass its path to `--resume` and specify additional updates with `--steps`. The checkpoint stores model weights, AdamW state, step, validation loss, sampling and training settings, the NumPy training generator state, and PyTorch CPU and MPS random states. Validation windows are reconstructed from the saved validation seed using the same data files.

### Full validation stream at step 1,100

A CPU inference pass over `data/val.bin` with `checkpoints/extended_best.pt` gave a mean next-token cross-entropy of **3.787474** across **212,739 targets**. The stream contains 212,740 tokens. Its first token supplies context for the first prediction, and every subsequent token is scored exactly once.

Evaluation used 831 windows of 256 targets, resetting context at each window. The final window used its actual length of three inputs and three shifted targets, without padding. The mean weights each target equally, including those last three. The separate **16-batch sampled measurement** at the same checkpoint was **3.792907** over 32,768 sampled target positions.

### Samples from step 1,100

These MPS samples use the pilot prompts, seed 42, temperature 0.8, and a 40-new-token limit.

```sh
.venv/bin/python generate.py --checkpoint checkpoints/extended_best.pt --prompt "Once upon a time" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
Once upon a time, there was a little boy named Timmy with the cold little girl who wanted to be new toy kids. One day, Lily really very cute.

The end. He saw the fire, but
```

```sh
.venv/bin/python generate.py --checkpoint checkpoints/extended_best.pt --prompt "Lily found a key" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
Lily found a key, very happy. It is a place with many cold prizegs the frog tried to build. Lily says, "

"What?" Sam says. "We can forget. "Thank you,
```

```sh
.venv/bin/python generate.py --checkpoint checkpoints/extended_best.pt --prompt "The little fox" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
The little fox.

The boy smiled and said that also were looking at the frog tried to build. They must not have to the really fun to the room and the end of the park.
```

Compared with the pilot’s “verysakes” opening, “there was a little boy named Timmy” reads like a story opening. The newer samples also use dialogue and sentence boundaries, but characters and events drift: Timmy gives way to Lily, the key disappears, and the fox gives way to a boy and a frog. Two prompts produce “the frog tried to build.” Three short samples at one seed show specific changes in phrasing and repetition. Broader story quality remains unmeasured.

## Continue training with full-stream validation

```sh
set -o pipefail
.venv/bin/python train.py --resume checkpoints/extended_best.pt --steps 4000 --full-validation | tee checkpoints/full.log
```

The MPS run restored the step-1,100 weights, AdamW state, NumPy training generator, and PyTorch CPU and MPS random states. It kept the existing batch size (8), context length (256), learning rate (0.0003), and gradient clipping norm (1.0). Every 500 additional updates it evaluated all 212,739 next-token targets using the windowing method above, including the last three targets. A strictly lower mean loss saves a new best to `checkpoints/full_best.pt`. Three consecutive checks without improvement stop the run.

| Total step | Training batch loss | Full validation loss | Elapsed seconds |
| ---: | ---: | ---: | ---: |
| 1100 | — | 3.787474 | 1.27 |
| 1600 | 3.570065 | 3.564659 | 13.53 |
| 2100 | 3.149242 | 3.402492 | 25.64 |
| 2600 | 3.224882 | 3.278572 | 37.98 |
| 3100 | 3.197868 | 3.175752 | 50.25 |
| 3600 | 2.852672 | 3.094749 | 62.42 |
| 4100 | 2.914826 | 3.028533 | 74.97 |
| 4600 | 2.787122 | 2.971569 | 87.28 |
| 5100 | 2.838360 | 2.920112 | 99.60 |

The run completed 4,000 additional updates in 99.71 seconds. The best checkpoint was step 5,100 with full-stream loss 2.920112. It reached the update limit.

```sh
.venv/bin/python generate.py --checkpoint checkpoints/full_best.pt --prompt "Once upon a time" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
Once upon a time, there was a little boy named Timmy. Timmy loved to play with his toys and drawings. One day, Timmy and his parents were playing hide and seek and seekan. Timmy learned that sometimes
```

```sh
.venv/bin/python generate.py --checkpoint checkpoints/full_best.pt --prompt "Lily found a key" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
Lily found a key in the table. It is a place with many treasures on the floor. Lily and Ben are kids. They have fun and put the card.

"Look, mom, the firework!
```

```sh
.venv/bin/python generate.py --checkpoint checkpoints/full_best.pt --prompt "The little fox" --max-new-tokens 40 --temperature 0.8 --seed 42
```

```text
The little fox laughed and protected with his tail.
```

With the same prompts and sampling settings, the new Timmy continuation keeps Timmy as the main character across several sentences. At step 1,100 it switched to Lily. The later sample still repeats “seek” and produces “seekan.” The key prompt now places the key in a scene with treasure, but drifts to a card and a firework. The fox prompt gives the fox an action and ends after one sentence, where the earlier sample switched to a boy and a frog. “Protected with his tail” leaves the object unclear. These are three short samples at one seed.

## Prepare the nested 100,000-story training set

From the project root, use the existing virtual environment:

```sh
.venv/bin/python prepare_data.py --split train --count 100000 --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --output data/train_100k.jsonl
.venv/bin/python encode_data.py --input data/train_100k.jsonl
.venv/bin/python verify_100k.py
```

The source is the official train split of `roneneldan/TinyStories` at revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. Selection takes the first 100,000 nonblank stories after a streaming shuffle with seed 42 and buffer size 10,000. JSONL preserves each story's original text. The encoder uses the existing tokenizer and little-endian uint16 format. The original no-argument commands still prepare and encode the 10k training and 1k validation splits.

Independent verification parsed all 100,000 records and re-encoded every story, checking each binary ID and exactly one trailing end-of-text ID (0) per record. The new files begin with all 10,000 original JSONL records and all 4,459,126 original binary bytes. The binary contains **22,926,675 tokens**, including **100,000 boundaries**, and occupies **45,853,350 bytes**. Each output is published by rename after its checks. The verifier publishes the local manifest after both full files pass. The data directory is Git-ignored.

Preparation, encoding, and verification all exited with status 0. Parquet pre-buffering was disabled for the streaming read; the earlier Arrow shutdown hang did not recur. If a future preparation process lingers after publication, verify the final file independently and inspect the process before terminating it. Record its actual exit status; a temporary file is incomplete.

Environment: Python 3.13.12, datasets 5.2.0, huggingface-hub 2.5.0, fsspec 2026.9.0, pyarrow 26.0.1, numpy 2.5.5, tokenizers 0.23.3.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/train_100k.jsonl` | 92,325,599 | `3fe3f3c6a2fdba2e486446fae5140406802674119129cedce1c1ce5ecded097e` |
| `data/train_100k.bin` | 45,853,350 | `d558359cd95f57efa0f4babdb6b7cd2228d841552b492153fb38fb27505ec530` |
| `data/train.jsonl` | 9,038,439 | `65df74f1026fb9498159e46499314b75681d41cddbbea97b28b77bd8c0b4ad45` |
| `data/train.bin` | 4,459,126 | `7912da80bc8f80869bcc155f79b4278df36f5bc997a4a9c26ab644ea9f0f7a15` |
| `data/val.jsonl` | 867,156 | `21d77d5084d91233e4d3ecb1c80e14ded68b2954901547d2d2a7825ddcd5430a` |
| `data/val.bin` | 425,480 | `fc94efa77656325e501266b6d54c6dfee38ca4028e464db9e150cdb6c9ec62d3` |
| `tokenizer/tokenizer.json` | 265,327 | `403ee540517ffe707f64e4b7a20573aa598d5e06bea2c31d9d852c3637ff9e58` |
| `data/train_100k.manifest.json` | 1,633 | `e7f9daf029dce795cfa3892f40fcef9dcea639593e133037322fe289419c9c94` |
