import unittest
import torch
from transformer.layers.decoder_layer import DecoderLayer

d_model = 512
h = 8
batch_size = 64
q_length = 100
d_ff = 2048
activation = 'relu'
k_length = 200

decoder_layer = DecoderLayer(
    h, d_model, d_ff, activation
)


class DecoderLayerTest(unittest.TestCase):
    def test_call(self):
        q = torch.ones((batch_size, q_length, d_model))
        k = torch.ones((batch_size, k_length, d_model))

        out, self_attn_weights, global_attn_weights = decoder_layer(q, k, None, None)

        self.assertEqual(
            list(out.shape),
            [batch_size, q_length, d_model]
        )

        self.assertEqual(
            list(self_attn_weights.shape),
            [batch_size, h, q_length, q_length]
        )

        self.assertEqual(
            list(global_attn_weights.shape),
            [batch_size, h, q_length, k_length]
        )


if __name__ == '__main__':
    unittest.main()
