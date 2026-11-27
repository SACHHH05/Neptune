import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


END_OF_TEXT = "<|endoftext|>"
TOKENIZER_PATH = Path("tokenizer/tokenizer.json")
EXAMPLE = "Hello, Neptune! I am learning to build a transformer."


def training_stories():
    # Yield one original story at a time from the training split.
    with open("data/train.jsonl", encoding="utf-8") as stories:
        for line in stories:
            yield json.loads(line)["text"]


def main():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # Start with all 256 byte symbols, then learn frequent pairs of pieces.
    trainer = trainers.BpeTrainer(
        vocab_size=4096,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[END_OF_TEXT],
    )
    tokenizer.train_from_iterator(training_stories(), trainer=trainer)
    TOKENIZER_PATH.parent.mkdir(exist_ok=True)
    tokenizer.save(str(TOKENIZER_PATH))

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("End-of-text ID:", tokenizer.token_to_id(END_OF_TEXT))
    encoded = tokenizer.encode(EXAMPLE)
    print("Pieces:", encoded.tokens)
    print("IDs:", encoded.ids)
    print("Decoded:", tokenizer.decode(encoded.ids))

    for text in [EXAMPLE, "  First line\n\nSecond  line  ", "Café, नमस्ते, 世界 🌊"]:
        # Include special tokens in this check so an extra boundary is visible.
        decoded = tokenizer.decode(tokenizer.encode(text).ids, skip_special_tokens=False)
        if decoded != text:
            raise ValueError(f"Round trip changed {text!r} to {decoded!r}")
        print(f"Exact round trip: {text!r}")


if __name__ == "__main__":
    main()
