import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data/corpus.txt"
MODEL_PATH = PROJECT_ROOT / "models/char_lstm.pt"
VOCAB_PATH = PROJECT_ROOT / "models/char_vocab.json"


class CharDataset(Dataset):
    def __init__(self, text, char_to_idx, sequence_length):
        self.sequence_length = sequence_length
        self.data = [char_to_idx[character] for character in text]

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, index):
        input_sequence = self.data[
            index:index + self.sequence_length
        ]
        target_sequence = self.data[
            index + 1:index + self.sequence_length + 1
        ]
        return (
            torch.tensor(input_sequence, dtype=torch.long),
            torch.tensor(target_sequence, dtype=torch.long),
        )


class CharLSTM(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_size=64,
        hidden_size=256,
        num_layers=2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(
            embed_size,
            hidden_size,
            num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, inputs, hidden=None):
        embedded = self.embedding(inputs)
        output, hidden = self.lstm(embedded, hidden)
        logits = self.fc(output)
        return logits, hidden


def build_vocabulary(text):
    characters = sorted(set(text))
    char_to_idx = {
        character: index
        for index, character in enumerate(characters)
    }
    idx_to_char = {
        index: character
        for character, index in char_to_idx.items()
    }
    return characters, char_to_idx, idx_to_char


def save_checkpoint(model, char_to_idx):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    VOCAB_PATH.write_text(
        json.dumps(
            char_to_idx,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def validate_saved_vocabulary(char_to_idx):
    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            "A saved model exists without models/char_vocab.json"
        )

    saved_char_to_idx = json.loads(
        VOCAB_PATH.read_text(encoding="utf-8")
    )
    if saved_char_to_idx != char_to_idx:
        raise ValueError(
            "The saved vocabulary does not match the corpus. "
            "Start a fresh training run instead of loading this checkpoint."
        )


def generate(
    model,
    seed_text,
    char_to_idx,
    idx_to_char,
    length=200,
    temperature=0.8,
):
    model.eval()
    generated_characters = list(seed_text)
    input_sequence = torch.tensor(
        [[char_to_idx[character] for character in seed_text]],
        dtype=torch.long,
    )

    hidden = None
    with torch.inference_mode():
        for _ in range(length):
            output, hidden = model(input_sequence, hidden)
            logits = output[0, -1, :] / temperature
            probabilities = torch.softmax(logits, dim=0)
            next_index = torch.multinomial(
                probabilities,
                num_samples=1,
            ).item()
            next_character = idx_to_char[next_index]
            generated_characters.append(next_character)
            input_sequence = torch.tensor(
                [[next_index]],
                dtype=torch.long,
            )

    model.train()
    return "".join(generated_characters)


def main():
    text = CORPUS_PATH.read_text(encoding="utf-8")
    characters, char_to_idx, idx_to_char = build_vocabulary(text)
    vocab_size = len(characters)

    print(f"Total characters: {len(text)}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary: {characters}")

    dataset = CharDataset(
        text,
        char_to_idx,
        sequence_length=100,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
    )

    model = CharLSTM(vocab_size)
    start_epoch = 0

    if MODEL_PATH.exists():
        validate_saved_vocabulary(char_to_idx)
        state_dict = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        start_epoch = 1
        print(
            "Resumed from checkpoint, starting at epoch "
            f"{start_epoch + 1}"
        )
    else:
        print("No checkpoint found, starting fresh")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5

    for epoch in range(start_epoch, num_epochs):
        total_loss = 0.0

        for input_batch, target_batch in dataloader:
            optimizer.zero_grad()
            output, _ = model(input_batch)
            output = output.view(-1, vocab_size)
            target_batch = target_batch.view(-1)
            loss = criterion(output, target_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(dataloader)
        print(
            f"Epoch {epoch + 1} / {num_epochs}, "
            f"Loss: {average_loss:.4f}"
        )

        save_checkpoint(model, char_to_idx)
        print(f"Checkpoint saved after epoch {epoch + 1}")

    print("\n--- Generated samples ---")
    print(
        generate(
            model,
            "mr darcy",
            char_to_idx,
            idx_to_char,
        )
    )
    print()
    print(
        generate(
            model,
            "elizabeth was",
            char_to_idx,
            idx_to_char,
        )
    )


if __name__ == "__main__":
    main()
