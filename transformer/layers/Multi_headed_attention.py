import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout_rate=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, 'd_model phải chia hết cho num_heads'
        self.num_heads = num_heads
        self.d_model = d_model
        self.depth = d_model // num_heads

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout_rate)
        self.resid_dropout = nn.Dropout(dropout_rate)

    def scaled_dot_product_attention(self, q, k, v, mask=None):
        """mask: 1.0 = bị che. Broadcast được tới (..., len_q, len_k)."""
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            logits = logits + mask * -1e9
        attention_weights = F.softmax(logits, dim=-1)
        attention_weights = self.attn_dropout(attention_weights)
        return torch.matmul(attention_weights, v), attention_weights

    def splitting_head(self, x):
        batch_size, length, _ = x.shape
        x = x.reshape(batch_size, length, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)

    def forward(self, q, k, v, mask=None):
        batch_size = q.shape[0]
        q = self.splitting_head(self.wq(q))
        k = self.splitting_head(self.wk(k))
        v = self.splitting_head(self.wv(v))

        out, attention_weights = self.scaled_dot_product_attention(q, k, v, mask)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, -1, self.d_model)
        return self.resid_dropout(self.dense(out)), attention_weights
