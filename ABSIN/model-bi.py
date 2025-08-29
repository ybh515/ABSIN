import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class base_model(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout, class_n=16, span_average=False, n_heads=8,
                 num_layers=1, pretrained_embeddings=None):
        super().__init__()

        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_embeddings, freeze=False)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)


        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.span_average = span_average
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, dropout=dropout)
        self.classifier = nn.Linear(hidden_dim * 3, class_n)
        self.layer_drop = nn.Dropout(dropout)

    def forward(self, inputs, weight=None):
        word_tokens = inputs['word_tokens']
        token_length = inputs['token_length']
        attention_mask = (word_tokens > 0).int()

        embedded = self.embedding(word_tokens)

        packed_embedded = pack_padded_sequence(
            embedded,
            token_length.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        lstm_out, _ = pad_packed_sequence(packed_output, batch_first=True)
        token_length_mask = sequence_mask(token_length)
        lstm_out = lstm_out * token_length_mask.unsqueeze(dim=-1).float()
        attn_output, _ = self.attention(lstm_out, lstm_out, lstm_out)
        max_seq = attn_output.shape[1]
        candidate_tag_mask = torch.triu(
            torch.ones(max_seq, max_seq, dtype=torch.int64, device=attn_output.device),
            diagonal=0
        ).unsqueeze(dim=0) * (
                                     token_length_mask.unsqueeze(dim=1) * token_length_mask.unsqueeze(dim=-1)
                             )

        boundary_table_features = torch.cat([
            attn_output.unsqueeze(dim=2).repeat(1, 1, max_seq, 1),
            attn_output.unsqueeze(dim=1).repeat(1, max_seq, 1, 1)
        ], dim=-1) * candidate_tag_mask.unsqueeze(dim=-1)

        span_table_features = form_raw_span_features(attn_output, candidate_tag_mask, is_average=self.span_average)

        table_features = torch.cat([boundary_table_features, span_table_features], dim=-1)
        logits = self.classifier(self.layer_drop(table_features)) * candidate_tag_mask.unsqueeze(dim=-1)

        outputs = {
            'logits': logits
        }

        if 'golden_label' in inputs and inputs['golden_label'] is not None:
            loss = calculate_loss(logits, inputs['golden_label'], candidate_tag_mask, weight=weight)
            outputs['loss'] = loss

        return outputs

    def inference(self, inputs):
        with torch.no_grad():
            outputs = self.forward(inputs)

        logits = outputs['logits']
        predictions = logits.argmax(dim=-1)
        probabilities = F.softmax(logits, dim=-1)

        threshold = 0.7  # Example threshold
        confident_predictions = self.apply_confidence_threshold(predictions, probabilities, threshold)

        return {
            'logits': logits,
            'predictions': confident_predictions
        }

    def apply_confidence_threshold(self, predictions, probabilities, threshold):
        batch_size, seq_len = predictions.size()
        confident_predictions = predictions.clone()

        for i in range(batch_size):
            prob = probabilities[i]
            pred = predictions[i]
            high_confidence_mask = prob.max(dim=-1).values > threshold
            confident_predictions[i][~high_confidence_mask] = -1

        return confident_predictions


def sequence_mask(lengths, max_len=None):
    batch_size = lengths.numel()
    max_len = max_len or lengths.max()
    return torch.arange(0, max_len, device=lengths.device).type_as(lengths).unsqueeze(0).expand(
        batch_size, max_len
    ) < (lengths.unsqueeze(1))


def form_raw_span_features(v, candidate_tag_mask, is_average=True):
    new_v = v.unsqueeze(dim=1) * candidate_tag_mask.unsqueeze(dim=-1)
    span_features = torch.matmul(new_v.transpose(1, -1).transpose(2, -1),
                                 candidate_tag_mask.unsqueeze(dim=1).float()).transpose(2, 1).transpose(2, -1)

    if is_average:
        _, max_seq, _ = v.shape
        sub_v = torch.tensor(range(1, max_seq + 1), device=v.device).unsqueeze(dim=-1) - torch.tensor(range(max_seq),
                                                                                                      device=v.device)
        sub_v = torch.where(sub_v > 0, sub_v, 1).T
        span_features = span_features / sub_v.unsqueeze(dim=0).unsqueeze(dim=-1)

    return span_features


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='none'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'none':
            return focal_loss
        elif self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            raise ValueError(f"Invalid reduction type: {self.reduction}")


def calculate_loss(logits, golden_label, candidate_tag_mask, weight=None):
    focal_loss_func = FocalLoss(alpha=0.25, gamma=2, reduction='none')
    focal_loss = focal_loss_func(logits.view(-1, logits.shape[-1]), golden_label.view(-1))
    return (focal_loss.view(golden_label.size()) * candidate_tag_mask).sum()