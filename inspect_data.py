from datasets import load_dataset


def main():
    stories = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    for number, story in enumerate(stories.take(3), start=1):
        print(f"Story {number}")
        print(story["text"])
        print()


if __name__ == "__main__":
    main()
