import argparse
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from batches import sample_batch, sample_ending_batch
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


@torch.inference_mode()
def validate_stream(model, tokens, length, batch_size, device, step):
    model.eval()
    count = len(tokens) - 1
    if count < 1:
        raise ValueError("Validation needs at least one next-token target")
    # Score consecutive windows. The last short window gets its own forward pass.
    total = 0.0
    start = 0
    while start < count:
        width = min(length, count - start)
        rows = min(batch_size, (count - start) // width)
        stop = start + rows * width
        ids = torch.from_numpy(tokens[start:stop + 1].astype(np.int64)).to(device)
        logits = model(ids[:-1].reshape(rows, width))
        losses = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), ids[1:], reduction="none"
        )
        total += losses.cpu().double().sum().item()
        start = stop
    if not math.isfinite(total):
        raise FloatingPointError(f"Non-finite full validation loss at step {step}")
    return total / count


def run(source, steps, full_validation=False, train_bin=Path('data/train.bin'),
        checkpoint_out=None, ending_focus=False):
    start = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    saved = torch.load(source, map_location="cpu", weights_only=True) if source else {}
    start_step = saved.get("step", 0)
    settings = saved.get("settings", {
        "batch_size": 8, "context_length": 256, "lr": 3e-4, "clip": 1.0,
        "train_seed": 43 if source else 42, "torch_seed": 42,
        "val_seed": 44 if source else 42, "val_batches": 16 if source else 4,
        "eval_every": 100 if source else 25,
    })
    checkpoint = Path("checkpoints/extended_best.pt" if source else "checkpoints/best.pt")
    full_validation = full_validation or settings.get("validation") == "full"
    if full_validation:
        if "optimizer" not in saved:
            raise ValueError("Full-validation continuation requires a resumable checkpoint")
        settings.update(eval_every=500, validation="full", patience=3)
        checkpoint = Path("checkpoints/full_best.pt")
    if ending_focus:
        settings["ending_focus"] = True
    if checkpoint_out is not None:
        checkpoint = checkpoint_out
    if source and checkpoint.resolve() == source.resolve():
        raise ValueError("Checkpoint output must differ from resume checkpoint")
    checkpoint.parent.mkdir(exist_ok=True)
    torch.manual_seed(settings["torch_seed"])
    train_rng = np.random.default_rng(settings["train_seed"])
    val_rng = np.random.default_rng(settings["val_seed"])
    batch_size, length = settings["batch_size"], settings["context_length"]
    train = np.memmap(train_bin, dtype=TOKEN_DTYPE, mode="r")
    boundaries = None
    if ending_focus:
        boundaries = np.flatnonzero(train == 0)
        boundaries = boundaries[boundaries >= length]
        if not len(boundaries):
            raise ValueError("Training stream has no usable story boundaries")
    val = np.memmap("data/val.bin", dtype=TOKEN_DTYPE, mode="r")
    # Rebuild the identical evaluation windows from their dedicated seed.
    val_batches = []
    for _ in range(0 if full_validation else settings["val_batches"]):
        x, y = sample_batch(val, batch_size, length, val_rng)
        val_batches.append((x.to(device), y.to(device)))

    model = NeptuneModel().to(device)
    if source:
        model.load_state_dict(saved["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    if "optimizer" in saved:
        optimizer.load_state_dict(saved["optimizer"])
        train_rng.bit_generator.state = saved["train_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "mps" and saved["mps_rng"] is not None:
            torch.mps.set_rng_state(saved["mps_rng"])
    elif source:
        print("Fresh AdamW: the pilot checkpoint contains no optimizer state.")
    print(f"Device: {device}, starting step: {start_step}", flush=True)

    best_loss = math.inf
    missed_checks = 0
    for step in range(start_step, start_step + steps + 1):
        if step > start_step:
            model.train()
            if ending_focus:
                x, y = sample_ending_batch(train, boundaries, batch_size, length, train_rng)
            else:
                x, y = sample_batch(train, batch_size, length, train_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = checked_loss(model, (x.to(device), y.to(device)), "training", step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"], error_if_nonfinite=True)
            optimizer.step()
            if step % 10 == 0:
                print(f"Step {step}: train {loss.item():.6f}, elapsed {time.perf_counter() - start:.2f}s", flush=True)

        if step == start_step or (step - start_step) % settings["eval_every"] == 0 or step == start_step + steps:
            if full_validation:
                val_loss = validate_stream(model, val, length, batch_size, device, step)
            else:
                val_loss = validate(model, val_batches, step)
            print(f"Step {step}: validation {val_loss:.6f}, elapsed {time.perf_counter() - start:.2f}s", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                missed_checks = 0
                state = {
                    "step": step, "validation_loss": val_loss, "settings": settings,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "train_rng": train_rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
                }
                with TemporaryDirectory(dir=checkpoint.parent) as folder:
                    temporary = Path(folder) / checkpoint.name
                    torch.save(state, temporary)
                    temporary.replace(checkpoint)
            elif full_validation:
                missed_checks += 1
                if missed_checks >= settings["patience"]:
                    print(f"Early stop at step {step}: {missed_checks} checks without improvement.")
                    break
    print(f"Best checkpoint: {checkpoint} (validation {best_loss:.6f})")
    print(f"Elapsed: {time.perf_counter() - start:.2f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Continue from a local Neptune checkpoint.")
    parser.add_argument("--steps", type=int, help="Number of additional updates.")
    parser.add_argument("--full-validation", action="store_true", help="Check the full stream every 500 updates, with patience 3.")
    parser.add_argument("--train-bin", type=Path, default=Path("data/train.bin"))
    parser.add_argument("--checkpoint-out", type=Path)
    parser.add_argument("--ending-focus", action="store_true",
                        help="End half of each batch at a story boundary.")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (1000 if args.resume else 100)
    if steps < 1:
        parser.error("--steps must be positive")
    try:
        run(args.resume, steps, args.full_validation, args.train_bin,
            args.checkpoint_out, args.ending_focus)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise SystemExit(f"Training stopped: device out of memory. {exc}") from exc
        raise


if __name__ == "__main__":
    main()
