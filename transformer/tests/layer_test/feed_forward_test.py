import unittest
import torch
from transformer.layers.feed_forward import point_wise_feed_forward_network

d_model = 512
batch_size = 64
q_length = 100

x = torch.ones((batch_size, q_length, d_model))


class FFFTest(unittest.TestCase):
    def test_fnn(self):
        network = point_wise_feed_forward_network(d_model=d_model, d_ff=2048)
        out = network(x)

        self.assertEqual(
            list(out.shape),
            [batch_size, q_length, d_model]
        )


if __name__ == '__main__':
    unittest.main()
