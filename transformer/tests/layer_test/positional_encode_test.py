import unittest
import torch
from transformer.layers.positional_encode import positional_encoding

q_length = 100
d_model = 512


class PositionEncodingTest(unittest.TestCase):
    def test_generate_positional_encoding(self):
        pos_encoding = positional_encoding(q_length, d_model)

        self.assertEqual(
            list(pos_encoding.shape),
            [1, q_length, d_model]
        )
        self.assertTrue(torch.all(torch.isfinite(pos_encoding)))
        self.assertAlmostEqual(pos_encoding[0, 0, 0].item(), 0.0, places=5)
        self.assertAlmostEqual(pos_encoding[0, 0, 1].item(), 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
