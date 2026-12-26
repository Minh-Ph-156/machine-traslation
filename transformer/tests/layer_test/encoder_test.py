import unittest
import torch
from transformer.layers.encoder import Encoder

d_model = 512
h = 8
n = 6
batch_size = 64
vocab_size = 8000
q_length = 100
d_ff = 2048
activation = 'relu'

encoder = Encoder(
    n, h, vocab_size, d_model, d_ff, activation
)


class EncoderTest(unittest.TestCase):
    def test_call(self):
        x = torch.randint(0, vocab_size, (batch_size, q_length), dtype=torch.long)

        out = encoder(x, None)

        self.assertEqual(
            list(out.shape),
            [batch_size, q_length, d_model]
        )


if __name__ == '__main__':
    unittest.main()
