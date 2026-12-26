import torch.nn as nn
from transformer.layers.Multi_headed_attention import MultiHeadAttention
from transformer.layers.feed_forward import point_wise_feed_forward_network


class EncoderLayer(nn.Module):
    """Encoder layer với Pre-Layer Normalization (Pre-LN).

    Pre-LN (normalize trước khi đưa vào sublayer) giúp:
    - Gradient flow ổn định hơn, tránh gradient vanishing/exploding
    - Hội tụ nhanh hơn và ổn định hơn so với Post-LN
    - Đặc biệt hiệu quả khi model sâu (nhiều layers)

    Ref: "On Layer Normalization in the Transformer Architecture" (Xiong et al., 2020)
    """
    def __init__(self, h, d_model, d_ff, activation='relu', dropout_rate=0.1, eps=1e-6):
        super(EncoderLayer, self).__init__()
        self.mha = MultiHeadAttention(d_model, h, dropout_rate)
        self.feed_forward = point_wise_feed_forward_network(d_model, d_ff, activation, dropout_rate)
        self.layer_norm1 = nn.LayerNorm(d_model, eps=eps)
        self.layer_norm2 = nn.LayerNorm(d_model, eps=eps)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x, mask=None):
        normed = self.layer_norm1(x)
        attn_out, _ = self.mha(normed, normed, normed, mask)
        out1 = x + self.dropout1(attn_out)

        normed = self.layer_norm2(out1)
        ffn_out = self.feed_forward(normed)
        return out1 + self.dropout2(ffn_out)
