import argparse
import math

import torch
from tokenizers import Tokenizer

from model import NeptuneModel


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens, temperature, device, top_p=1.0):
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    end_id = tokenizer.token_to_id("<|endoftext|>")
    context_length = model.embeddings.position_embeddings.num_embeddings
    for _ in range(max_new_tokens):
        # For an empty prompt, use the story boundary as the initial context.
        context = ids[-context_length:] or [end_id]
        inputs = torch.tensor([context], dtype=torch.long, device=device)
        scores = model(inputs)[0, -1]
        if temperature == 0:
            next_id = scores.argmax().item()
        else:
            probabilities = ((scores - scores.max()) / temperature).softmax(dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_ids = torch.sort(probabilities, descending=True)
                # Keep the first token that reaches the cumulative threshold.
                excluded = sorted_probs.cumsum(dim=-1) - sorted_probs >= top_p
                sorted_probs[excluded] = 0
                probabilities = torch.zeros_like(probabilities).scatter(0, sorted_ids, sorted_probs)
            next_id = torch.multinomial(probabilities, 1).item()
        if next_id == end_id:
            break
        ids.append(next_id)
    return tokenizer.decode(ids, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description="Continue a prompt with a Neptune checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8, help="Use 0 for greedy decoding.")
    parser.add_argument("--top-p", type=float, default=1.0,
                        help="Sample from the smallest probability mass reaching this value (default: 1).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = NeptuneModel()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

    torch.manual_seed(args.seed)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens,
                   args.temperature, device, args.top_p))


if __name__ == "__main__":
    main()
