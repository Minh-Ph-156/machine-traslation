import torch
import torch.nn as nn
from transformer.layers.encoder import Encoder
from transformer.layers.decoder import Decoder


class Transformer(nn.Module):
    def __init__(self, n, h, inp_vocab_size, targ_vocab_size, d_model, d_ff,
                 activation='relu', dropout_rate=0.1, eps=1e-6, max_len=5000):
        super(Transformer, self).__init__()
        self.encoder = Encoder(n, h, inp_vocab_size, d_model, d_ff, activation, dropout_rate, eps, max_len)
        self.decoder = Decoder(n, h, targ_vocab_size, d_model, d_ff, activation, dropout_rate, eps, max_len)
        self.ffn = nn.Linear(d_model, targ_vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Khởi tạo Xavier uniform cho Linear layers và Normal distribution cho Embedding layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=module.embedding_dim ** -0.5)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].fill_(0)

    def forward(self, encoder_in, decoder_in, encoder_padding_mask=None,
                decoder_look_ahead_mask=None, decoder_padding_mask=None):
        encoder_out = self.encoder(encoder_in, encoder_padding_mask)
        decoder_out, _ = self.decoder(decoder_in, encoder_out,
                                      decoder_look_ahead_mask, decoder_padding_mask)
        return self.ffn(decoder_out)
