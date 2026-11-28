import numpy as np
import torch

from encode_data import TOKEN_DTYPE


def sample_batch(tokens, batch_size, context_length, rng):
    if batch_size < 1 or context_length < 1:
        raise ValueError("Batch size and context length must be positive")
    if len(tokens) <= context_length:
        raise ValueError("The split needs at least context_length + 1 tokens")

    # Each window needs one extra token for the final target.
    starts = rng.integers(len(tokens) - context_length, size=batch_size)
    # Stories share one stream, so a window crossing a story boundary
    # includes the <|endoftext|> token written between the stories.
    windows = np.stack([tokens[start:start + context_length + 1] for start in starts])
    batch = torch.from_numpy(windows.astype(np.int64))
    return batch[:, :-1], batch[:, 1:]


def sample_ending_batch(tokens, boundaries, batch_size, context_length, rng):
    if batch_size % 2:
        raise ValueError("Ending batches need an even batch size")
    focused = batch_size // 2
    endings = rng.choice(boundaries, size=focused)
    starts = endings - context_length
    windows = np.stack([tokens[start:end + 1] for start, end in zip(starts, endings)])
    focused_batch = torch.from_numpy(windows.astype(np.int64))
    random_x, random_y = sample_batch(tokens, focused, context_length, rng)
    return (torch.cat((focused_batch[:, :-1], random_x)),
            torch.cat((focused_batch[:, 1:], random_y)))


def main():
    splits = {
        split: np.memmap(f"data/{split}.bin", dtype=TOKEN_DTYPE, mode="r")
        for split in ("train", "val")
    }
    rng = np.random.default_rng(42)
    x, y = sample_batch(splits["train"], batch_size=8, context_length=256, rng=rng)
    print("x[0, :8] =", x[0, :8].tolist())
    print("y[0, :8] =", y[0, :8].tolist())
    print("x shape:", tuple(x.shape), "dtype:", x.dtype)
    print("y shape:", tuple(y.shape), "dtype:", y.dtype)
    print("y[:, :-1] equals x[:, 1:]:", torch.equal(y[:, :-1], x[:, 1:]))


if __name__ == "__main__":
    main()
