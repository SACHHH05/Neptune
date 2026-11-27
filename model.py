import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from batches import sample_batch
from encode_data import TOKEN_DTYPE


class NeptuneEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embeddings = nn.Embedding(4096, 256)
        self.position_embeddings = nn.Embedding(256, 256)

    def forward(self, input_ids):
        if input_ids.ndim != 2:
            raise ValueError("Expected input_ids with shape (batch, sequence_length)")
        sequence_length = input_ids.shape[1]
        context_length = self.position_embeddings.num_embeddings
        if sequence_length > context_length:
            raise ValueError(f"Sequence length {sequence_length} exceeds context length {context_length}")

        # Each sequence uses the same position numbers, starting at zero.
        positions = torch.arange(sequence_length, device=input_ids.device)
        return self.token_embeddings(input_ids) + self.position_embeddings(positions)


class CausalSelfAttentionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(256, 64, bias=False)
        self.key = nn.Linear(256, 64, bias=False)
        self.value = nn.Linear(256, 64, bias=False)

    def forward(self, x, return_weights=False):
        if x.ndim != 3 or x.shape[-1] != 256 or not 1 <= x.shape[1] <= 256:
            raise ValueError("Expected (batch, sequence_length, 256) with sequence_length from 1 to 256")

        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = (q @ k.transpose(-2, -1)) / (64 ** 0.5)
        length = x.shape[1]
        future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        # Softmax assigns zero weight to future positions scored at negative infinity.
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        output = weights @ v
        if return_weights:
            return output, weights
        return output


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([CausalSelfAttentionHead() for _ in range(4)])
        self.projection = nn.Linear(256, 256)

    def forward(self, x, return_heads=False):
        combined = torch.cat([head(x) for head in self.heads], dim=-1)
        projected = self.projection(combined)
        if return_heads:
            return projected, combined
        return projected


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(256, 1024),
            nn.GELU(),
            nn.Linear(1024, 256),
        )

    def forward(self, x):
        # The same network processes each position independently.
        # Token-to-token mixing happens in attention.
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(256)
        self.attention = MultiHeadAttention()
        self.norm2 = nn.LayerNorm(256)
        self.feed_forward = FeedForward()

    def forward(self, x):
        # Add context from attention to the matching token and feature in x.
        x = x + self.attention(self.norm1(x))
        # Add each token's feed-forward update to that same token's features.
        x = x + self.feed_forward(self.norm2(x))
        return x


class NeptuneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = NeptuneEmbeddings()
        self.blocks = nn.Sequential(*(TransformerBlock() for _ in range(4)))
        self.final_norm = nn.LayerNorm(256)
        self.lm_head = nn.Linear(256, 4096)

    def forward(self, input_ids, targets=None):
        hidden = self.blocks(self.embeddings(input_ids))
        logits = self.lm_head(self.final_norm(hidden))
        if targets is None:
            return logits
        if targets.shape != input_ids.shape:
            raise ValueError("Expected one next-token target per input ID")

        # Each row of scores is compared with the next-token ID from batches.py.
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def demo_language_model(tokens, device):
    torch.manual_seed(42)
    model = NeptuneModel().to(device).eval()
    inputs, targets = sample_batch(tokens, batch_size=2, context_length=16, rng=np.random.default_rng(42))
    inputs, targets = inputs.to(device), targets.to(device)
    with torch.no_grad():
        logits, loss = model(inputs, targets)
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        changed = inputs.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % logits.size(-1)
        torch.testing.assert_close(model(changed)[:, :8], logits[:, :8])

    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model input shape:", tuple(inputs.shape))
    print("Logits shape:", tuple(logits.shape))
    print("Target shape:", tuple(targets.shape))
    print(f"Trainable parameters: {count:,}")
    print(f"Initial loss: {loss.item():.6f}")
    print("Logits and loss are finite. Prefix logits passed the causality check.")


def main():
    torch.manual_seed(42)
    tokens = np.memmap("data/train.bin", dtype=TOKEN_DTYPE, mode="r")
    x, _ = sample_batch(tokens, batch_size=8, context_length=256, rng=np.random.default_rng(42))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    embeddings = NeptuneEmbeddings().to(device)
    x = x.to(device)
    with torch.no_grad():
        output = embeddings(x)

    print("Device:", output.device)
    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(output.shape))
    print(f"Token embedding parameters: {embeddings.token_embeddings.weight.numel():,}")
    print(f"Position embedding parameters: {embeddings.position_embeddings.weight.numel():,}")

    head = CausalSelfAttentionHead().to(device)
    with torch.no_grad():
        attended, weights = head(output[:1, :4], return_weights=True)
    row_sums = weights.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums))
    assert (weights.triu(1) == 0).all()
    assert torch.isfinite(attended).all() and torch.isfinite(weights).all()
    print("Token IDs:", x[0, :4].tolist())
    print("Attention weights:", weights[0].cpu(), sep="\n")
    print("Entries above the diagonal are zero because those tokens are in the future.")
    print("Row sums:", row_sums[0].cpu())
    print("Attention output shape:", tuple(attended.shape))
    print("All weights and outputs are finite.")

    attention = MultiHeadAttention().to(device)
    with torch.no_grad():
        projected, combined = attention(output, return_heads=True)
        # Change every token in the second half and compare the first half.
        midpoint = x.shape[1] // 2
        changed = x.clone()
        vocab_size = embeddings.token_embeddings.num_embeddings
        changed[:, midpoint:] = (changed[:, midpoint:] + 1) % vocab_size
        changed_output = attention(embeddings(changed))

    assert torch.isfinite(projected).all()
    torch.testing.assert_close(projected[:, :midpoint], changed_output[:, :midpoint])
    print("Multi-head input shape:", tuple(output.shape))
    print("Concatenated-head shape:", tuple(combined.shape))
    print("Projected output shape:", tuple(projected.shape))
    print("All multi-head outputs are finite.")
    print(f"Changing the last {x.shape[1] - midpoint} tokens preserved the first {midpoint} outputs.")

    feed_forward = FeedForward().to(device)
    with torch.no_grad():
        features = feed_forward(projected)
        changed_input = projected.clone()
        changed_input[0, 0] += 1
        changed_features = feed_forward(changed_input)

    assert features.shape == projected.shape
    assert torch.isfinite(features).all()
    changed_positions = (features != changed_features).any(dim=-1)
    assert changed_positions[0, 0] and changed_positions.sum().item() == 1
    print("FFN input shape:", tuple(projected.shape))
    print("FFN output shape:", tuple(features.shape))
    print("All FFN outputs are finite.")
    print("Changing one token's FFN input changed only its own output.")

    block = TransformerBlock().to(device).eval()
    with torch.no_grad():
        for ids in (x[:1, :4], x):
            block_input = embeddings(ids)
            result = block(block_input)
            assert result.shape == block_input.shape
            assert torch.isfinite(result).all()

            prefix_length = ids.shape[1] // 2
            changed_ids = ids.clone()
            changed_ids[:, prefix_length:] = (changed_ids[:, prefix_length:] + 1) % vocab_size
            changed_result = block(embeddings(changed_ids))
            torch.testing.assert_close(result[:, :prefix_length], changed_result[:, :prefix_length])
            print(f"Block {tuple(block_input.shape)} -> {tuple(result.shape)}: "
                  f"finite outputs; first {prefix_length} positions passed the causality check.")

    demo_language_model(tokens, device)


if __name__ == "__main__":
    main()
