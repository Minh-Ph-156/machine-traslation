import torch.nn as nn
from transformer.layers.Multi_headed_attention import MultiHeadAttention
from transformer.layers.feed_forward import point_wise_feed_forward_network


class DecoderLayer(nn.Module):
    """Decoder layer với Pre-Layer Normalization (Pre-LN).

    Pre-LN giúp decoder ổn định hơn khi kết hợp 3 sublayer:
    self-attention, cross-attention, và feed-forward.
    """
    def __init__(self, h, d_model, d_ff, activation='relu', dropout_rate=0.1, eps=1e-6):
        super(DecoderLayer, self).__init__()
        self.self_mha = MultiHeadAttention(d_model, h, dropout_rate)
        self.cross_mha = MultiHeadAttention(d_model, h, dropout_rate)
        self.feed_forward = point_wise_feed_forward_network(d_model, d_ff, activation, dropout_rate)
        self.layer_norm1 = nn.LayerNorm(d_model, eps=eps)
        self.layer_norm2 = nn.LayerNorm(d_model, eps=eps)
        self.layer_norm3 = nn.LayerNorm(d_model, eps=eps)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.dropout3 = nn.Dropout(dropout_rate)

    def forward(self, q, encoder_out, look_ahead_mask=None, padding_mask=None):
        normed = self.layer_norm1(q)
        self_out, self_attn_weights = self.self_mha(normed, normed, normed, look_ahead_mask)
        q = q + self.dropout1(self_out)

        normed = self.layer_norm2(q)
        cross_out, global_attn_weights = self.cross_mha(normed, encoder_out, encoder_out, padding_mask)
        q = q + self.dropout2(cross_out)

        normed = self.layer_norm3(q)
        ffn_out = self.feed_forward(normed)
        output = q + self.dropout3(ffn_out)
        return output, self_attn_weights, global_attn_weights
