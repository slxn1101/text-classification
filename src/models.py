import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_filters=128,
        kernel_sizes=(3, 4, 5),
        dropout=0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=kernel_size) for kernel_size in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, input_ids):
        mask = (input_ids != 0).float()
        embedded = self.embedding(input_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            output = F.relu(conv(embedded))
            valid = mask[:, : output.size(2)]
            output = output.masked_fill(~valid.bool().unsqueeze(1), -1e9)
            pooled.append(output.max(dim=2).values)
        features = torch.cat(pooled, dim=1)
        features = self.dropout(features)
        return self.fc(features).squeeze(1)


class BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=1,
        dropout=0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, 1)

    def forward(self, input_ids):
        mask = (input_ids != 0).float()
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        output_packed, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(output_packed, batch_first=True, total_length=input_ids.size(1))
        mask_expanded = mask.unsqueeze(-1)
        avg_pool = (output * mask_expanded).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        max_input = output.masked_fill(~mask_expanded.bool(), -1e9)
        max_pool = max_input.max(dim=1).values
        features = torch.cat([avg_pool, max_pool], dim=1)
        features = self.dropout(features)
        return self.fc(features).squeeze(1)


def build_model(model_name, vocab_size, config):
    model_config = config["deep"][model_name]
    if model_name == "textcnn":
        return TextCNN(
            vocab_size=vocab_size,
            embedding_dim=config["deep"]["embedding_dim"],
            num_filters=model_config["num_filters"],
            kernel_sizes=model_config["kernel_sizes"],
            dropout=model_config["dropout"],
        )
    if model_name == "bilstm":
        return BiLSTM(
            vocab_size=vocab_size,
            embedding_dim=config["deep"]["embedding_dim"],
            hidden_dim=model_config["hidden_dim"],
            num_layers=model_config["num_layers"],
            dropout=model_config["dropout"],
        )
    raise ValueError(f"Unsupported model: {model_name}")
