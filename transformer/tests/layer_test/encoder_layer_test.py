import unittest
import torch
from transformer.layers.encoder_layer import EncoderLayer

d_model = 512
h = 8
batch_size = 64
q_length = 100
d_ff = 2048
activation = 'relu'

encoder_layer = EncoderLayer(
    h, d_model, d_ff, activation
)


class EncoderLayerTest(unittest.TestCase):
    def test_call(self):
        x = torch.ones((batch_size, q_length, d_model))

        out = encoder_layer(x, None)

        self.assertEqual(
            list(out.shape),
            [batch_size, q_length, d_model]
        )


if __name__ == '__main__':
    unittest.main()
