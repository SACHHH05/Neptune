import numpy as np
import torch
from torch import nn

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


def main():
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


if __name__ == "__main__":
    main()
