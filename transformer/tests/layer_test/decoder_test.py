import unittest
import torch
from transformer.layers.decoder import Decoder

d_model = 512
h = 8
n = 6
batch_size = 64
vocab_size = 10000
q_length = 100
d_ff = 2048
activation = 'relu'
k_length = 200

decoder = Decoder(
    n, h, vocab_size, d_model, d_ff, activation
)

encoder_out = torch.ones((
    batch_size, k_length, d_model
))


class DecoderTest(unittest.TestCase):
    def test_call(self):
        q = torch.randint(0, vocab_size, (batch_size, q_length), dtype=torch.long)

        out, attentionWeights = decoder(q, encoder_out, None, None)

        self.assertEqual(
            list(out.shape),
            [batch_size, q_length, d_model]
        )

        self.assertEqual(
            list(attentionWeights['decoder_layer_1_self_attn_weights'].shape),
            [batch_size, h, q_length, q_length]
        )

        self.assertEqual(
            list(attentionWeights['decoder_layer_1_global_attn_weights'].shape),
            [batch_size, h, q_length, k_length]
        )


if __name__ == '__main__':
    unittest.main()
