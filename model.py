import re
from typing import Callable, Iterable
from collections import Counter
from collections.abc import Collection

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

TokenizerType = Callable[[str], list[str]]

def collate_fn(batch):
    token_ids_list, lengths, labels = zip(*batch)

    padded = pad_sequence(token_ids_list, batch_first=True, padding_value=0)
    lengths = torch.stack(lengths)
    labels = torch.vstack(labels)
    
    return padded, lengths, labels


class TokenizingVocabulary:
    def __init__(
        self,
        tokenizer: TokenizerType,
        vocab: dict[str, int] | None = None
    ) -> None:
        self.vocab = vocab if vocab is not None else dict()
        self.tokenizer = tokenizer
        self._max_size = self.actual_size()
    
    def tokenize(self, text: str) -> list[str]:
        return self.tokenizer(text)

    def encode(self, text: str, max_length: int | None = 100) -> list[int]:
        tokens = self.tokenize(text)
        encoded = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens]

        if max_length is not None:
            encoded = encoded[:max_length]

        return encoded
    
    def decode(self, indicies: list[int]) -> str:
        vocab = self._build_reverse_vocab()
        return ' '.join([vocab.get(idx, '<unk>') for idx in indicies])

    def build(self, words: Iterable[str], max_vocab_size: int = 1000) -> None:
        # Начинаем с idx = 2 чтобы можно было делать padding из 0
        # Делаем max_vocab_size - 3 чтобы оставить id-шку под <unk> и <pad>
        counter = Counter(words)
        self.vocab = {word: idx for idx, (word, _) in enumerate(counter.most_common(max_vocab_size - 3), start=2)}
        self.vocab['<pad>'] = 0
        self.vocab['<unk>'] = 1
        self._max_size = max_vocab_size
    
    def build_from_sources(self, phrases: list[str], max_vocab_size: int = 1000) -> None:
        tokens_list = map(self.tokenize, phrases)
        tokens = [token for tokens in tokens_list for token in tokens]

        self.build(tokens, max_vocab_size)

    def max_size(self) -> int:
        return self._max_size

    def actual_size(self) -> int:
        return len(self.vocab)

    def _build_reverse_vocab(self) -> dict[int, str]:
        return {idx: word for word, idx in self.vocab.items()}


def simple_tokenizer(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())


class TextDataset(Dataset):
    def __init__(
        self,
        texts: Collection,
        labels: Collection,
        vocab: TokenizingVocabulary,
        max_tokens_length: int = 100,
        device: str | None = None
    ) -> None:
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_tokens_length = max_tokens_length
        self.device = device

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = float(self.labels[idx])

        # Просто на всякий случай, чтобы точно не ошибиться с размерностями
        if isinstance(text, (list, tuple)) or hasattr(text, "shape"):
            text = text[0]
    
        tokens = self.vocab.encode(text, self.max_tokens_length)

        # Если вдруг токены пусты, чтобы не сломать паддинг в вызове collate
        if len(tokens) == 0:
            tokens = [self.vocab.vocab['<unk>']]

        token_ids = torch.tensor(tokens, dtype=torch.int64, device=self.device)
        length = torch.tensor(len(tokens), dtype=torch.int64)
        label = torch.tensor([label], dtype=torch.float32, device=self.device)
        
        return token_ids, length, label


class ToxicClassifier(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            embedding_dim: int,
            hidden_dim: int,
            output_dim: int = 1,
            dropout_prob: float = 0.5,
            num_layers: int = 1
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout_prob if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, lengths):
        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)

        last_hidden = hidden[-1]
        logits = self.fc(self.dropout(last_hidden))

        return logits


class ModelHolder:
    def __init__(
            self,
            model: nn.Module,
            vocab: TokenizingVocabulary,
            max_tokens_length: int = 100
    ) -> None:
        self.model = model
        self.vocab = vocab
        self.max_tokens_length = max_tokens_length

    def train(self, dataloader, epochs: int = 5, lr: float = 1e-3, pos_weight=None):
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.model.train()

        for epoch in range(1, epochs + 1):
            total_loss = 0.0

            for inputs, lengths, labels in dataloader:
                optimizer.zero_grad()
                logits = self.model(inputs, lengths)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"Epoch {epoch}: loss={total_loss/len(dataloader):.4f}")

    def evaluate(self, dataloader, score_factory):
        self.model.eval()
        all_predictions, all_labels = [], []

        with torch.no_grad():
            for inputs, lengths, labels in dataloader:
                logits = self.model(inputs, lengths)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).to(torch.int64)

                all_predictions.extend(preds.squeeze(1).detach().cpu().numpy())
                all_labels.extend(labels.squeeze(1).detach().cpu().numpy().astype(int))

        return score_factory(all_labels, all_predictions)

    def predict(self, text, device=None):
        self.model.eval()

        tokenized = self.vocab.encode(str(text), max_length=None)[:self.max_tokens_length]
        length = len(tokenized)
        token_ids = torch.tensor([tokenized], dtype=torch.int64)
        lengths = torch.tensor([length], dtype=torch.int64)

        if device:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)

        with torch.no_grad():
            logits = self.model(token_ids, lengths)
            prob = torch.sigmoid(logits).item()
        
        return prob
