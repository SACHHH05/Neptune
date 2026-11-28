import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from batches import sample_batch
from encode_data import TOKEN_DTYPE
from model import NeptuneModel


def checked_loss(model, batch, phase, step):
    _, loss = model(*batch)
    if not math.isfinite(loss.item()):
        raise FloatingPointError(f"Non-finite {phase} loss at step {step}")
    return loss


@torch.no_grad()
def validate(model, batches, step):
    model.eval()
    losses = [checked_loss(model, batch, "validation", step).item() for batch in batches]
    return sum(losses) / len(losses)


def main():
    start = time.perf_counter()
    torch.manual_seed(42)
    train_rng = np.random.default_rng(42)
    val_rng = np.random.default_rng(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    train = np.memmap("data/train.bin", dtype=TOKEN_DTYPE, mode="r")
    val = np.memmap("data/val.bin", dtype=TOKEN_DTYPE, mode="r")
    # Sample once so every validation measures the same next-token predictions.
    val_batches = []
    for _ in range(4):
        x, y = sample_batch(val, 8, 256, val_rng)
        val_batches.append((x.to(device), y.to(device)))

    model = NeptuneModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    checkpoint = Path("checkpoints/best.pt")
    checkpoint.parent.mkdir(exist_ok=True)
    best_loss = math.inf

    for step in range(101):
        # Step zero measures the untrained model. Each later step updates it once.
        if step > 0:
            model.train()
            x, y = sample_batch(train, 8, 256, train_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = checked_loss(model, (x.to(device), y.to(device)), "training", step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 10 == 0:
                print(f"Step {step}: train {loss.item():.6f}, elapsed {time.perf_counter() - start:.2f}s", flush=True)

        if step % 25 == 0:
            val_loss = validate(model, val_batches, step)
            print(f"Step {step}: validation {val_loss:.6f}", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                with TemporaryDirectory(dir=checkpoint.parent) as folder:
                    temporary = Path(folder) / checkpoint.name
                    torch.save({"step": step, "validation_loss": val_loss,
                                "model": model.state_dict()}, temporary)
                    temporary.replace(checkpoint)

    print(f"Best checkpoint: {checkpoint} (validation {best_loss:.6f})")
    print(f"Elapsed: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
