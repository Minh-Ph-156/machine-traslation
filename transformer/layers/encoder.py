import math
import torch.nn as nn
from transformer.layers.encoder_layer import EncoderLayer
from transformer.layers.positional_encode import positional_encoding


class Encoder(nn.Module):
    def __init__(self, n, h, vocab_size, d_model, d_ff, activation='relu',
                 dropout_rate=0.1, eps=1e-6, max_len=5000):
        super(Encoder, self).__init__()
        self.d_model = d_model
        self.word_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.register_buffer('pos_encoding', positional_encoding(max_len, d_model), persistent=False)
        self.encoder_layers = nn.ModuleList()
        for _ in range(n):
            self.encoder_layers.append(EncoderLayer(h, d_model, d_ff, activation, dropout_rate, eps))
        self.embed_dropout = nn.Dropout(dropout_rate)
        self.final_layer_norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x, mask=None):
        length = x.shape[1]
        out = self.word_embedding(x) * math.sqrt(self.d_model) + self.pos_encoding[:, :length, :]
        out = self.embed_dropout(out)
        for layer in self.encoder_layers:
            out = layer(out, mask)
        return self.final_layer_norm(out)
