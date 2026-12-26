import math
import torch.nn as nn
from transformer.layers.positional_encode import positional_encoding
from transformer.layers.decoder_layer import DecoderLayer


class Decoder(nn.Module):
    def __init__(self, n, h, vocab_size, d_model, d_ff, activation='relu',
                 dropout_rate=0.1, eps=1e-6, max_len=5000):
        super(Decoder, self).__init__()
        self.d_model = d_model
        self.word_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.register_buffer('pos_encoding', positional_encoding(max_len, d_model), persistent=False)
        self.decoder_layers = nn.ModuleList()
        for _ in range(n):
            self.decoder_layers.append(DecoderLayer(h, d_model, d_ff, activation, dropout_rate, eps))
        self.embed_dropout = nn.Dropout(dropout_rate)
        self.final_layer_norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, q, encoder_out, look_ahead_mask=None, padding_mask=None):
        length = q.shape[1]
        decoder_out = self.word_embedding(q) * math.sqrt(self.d_model) + self.pos_encoding[:, :length, :]
        decoder_out = self.embed_dropout(decoder_out)

        attention_weights = {}
        for i, layer in enumerate(self.decoder_layers):
            decoder_out, self_w, global_w = layer(decoder_out, encoder_out,
                                                  look_ahead_mask, padding_mask)
            attention_weights['decoder_layer_{}_self_attn_weights'.format(i + 1)] = self_w
            attention_weights['decoder_layer_{}_global_attn_weights'.format(i + 1)] = global_w
        return self.final_layer_norm(decoder_out), attention_weights
