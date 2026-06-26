# read the corpus
with open('data/corpus.txt', 'r', encoding = 'utf-8') as f:
    text = f.read()

print(f"Total characters: {len(text)}")

# build the vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)

print(f"Vocabular size: {vocab_size}")
print(f"Vocabulary: {chars}")

# create char to int and int to char mappings
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

# building CharDataset and training windows
import torch
import os
from torch.utils.data import Dataset

class CharDataset(Dataset):
    def __init__(self, text, char_to_idx, seq_len):
        self.seq_len = seq_len
        self.char_to_idx = char_to_idx
        # encode text to ints
        self.data = [char_to_idx[ch] for ch in text]
    
    def __len__(self):
        return len(self.data) - self.seq_len
    
    def __getitem__(self, idx):
        input_seq = self.data[idx : idx + self.seq_len]
        target_seq = self.data[idx + 1 : idx + self.seq_len + 1]
        return torch.tensor(input_seq), torch.tensor(target_seq)
    
# CharLSTM model
import torch.nn as nn

class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embed_size = 64, hidden_size = 256, num_layers = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first = True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden = None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

# dataloader
from torch.utils.data import DataLoader

seq_len = 100
batch_size = 64

dataset = CharDataset(text, char_to_idx, seq_len)
dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True)

# instantiating model, optimizer, and loss function
model = CharLSTM(vocab_size)

# resuming from previous save if applicable
start_epoch = 0
if os.path.exists('models/char_lstm.pt'):
    model.load_state_dict(torch.load('models/char_lstm.pt'))
    start_epoch = 1   # update this manually to match how many epochs are actually saved
    print(f"Resumed from checkpoint, starting at epoch {start_epoch + 1}")
else:
    print("No checkpoint found, starting fresh")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

# training loop
num_epochs = 5

for epoch in range(start_epoch, num_epochs):
    total_loss = 0
    for input_batch, target_batch in dataloader:
        optimizer.zero_grad()

        output, _ = model(input_batch)

        output = output.view(-1, vocab_size)
        target_batch = target_batch.view(-1)

        loss = criterion(output, target_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch + 1} / {num_epochs}, Loss: {avg_loss:.4f}")

    # save checkpoint after each epoch
    torch.save(model.state_dict(), 'models/char_lstm.pt')
    print(f"Checkpoint saved after epoch {epoch + 1}")

# generate function
def generate(model, seed_str, char_to_idx, idx_to_char, length = 200, temperature = 0.8):
    model.eval()
    chars_generated = [ch for ch in seed_str]
    input_seq = torch.tensor([[char_to_idx[ch] for ch in seed_str]])

    hidden = None
    with torch.no_grad():
        for _ in range(length):
            output, hidden = model(input_seq, hidden)
            last_logits = output[0, -1, :]

            scaled_logits = last_logits / temperature
            probs = torch.softmax(scaled_logits, dim = 0)

            next_idx = torch.multinomial(probs, num_samples = 1).item()
            next_char = idx_to_char[next_idx]

            chars_generated.append(next_char)
            input_seq = torch.tensor([[next_idx]])

    model.train()
    return ''.join(chars_generated)

# save the trained model
# torch.save(model.state_dict(), 'models/char_lstm.pt')
# print("Model saved to models/char_lstm.pt")

# test generation with example seed strings
print("\n--- Generated samples ---")
print(generate(model, "mr darcy", char_to_idx, idx_to_char, length = 200, temperature = 0.8))
print()
print(generate(model, "elizabeth was", char_to_idx, idx_to_char, length = 200, temperature = 0.8))