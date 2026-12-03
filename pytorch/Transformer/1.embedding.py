import torch
import torch.nn as nn

vocab = {
    "<PAD>": 0,
    "<UNK>": 1,
    "I": 2,
    "ove": 3,
    "AI": 4,
    "robot": 5
}

text = "I love AI"
words = text.split()
token_ids = [
    vocab.get(word, vocab["<UNK>"])
    for word in words
]
tokens = torch.tensor(token_ids)

embedding = nn.Embedding(
    num_embeddings = len(vocab),
    embedding_dim = 4
)
output = embedding(tokens)

print(words)
print(tokens)
print(output)
print(output.shape)