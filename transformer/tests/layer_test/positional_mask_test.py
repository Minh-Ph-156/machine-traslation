import unittest
import torch
from transformer.layers.positional_mask import (
    generate_look_ahead_mask,
    generate_mask,
    generate_padding_mask,
)


class MaskGeneratingTest(unittest.TestCase):
    def test_generate_padding_mask(self):
        inp = torch.tensor([[7, 6, 0], [1, 2, 3], [0, 0, 0]], dtype=torch.long)

        exp = torch.tensor([[[[0., 0., 1.]]], [[[0., 0., 0.]]], [[[1., 1., 1.]]]], dtype=torch.float32)

        padding_mask = generate_padding_mask(inp)

        self.assertTrue(
            torch.equal(padding_mask, exp)
        )

    def test_generate_look_ahead_mask(self):
        inp = torch.rand((1, 3))

        exp = torch.tensor([[0., 1., 1.], [0., 0., 1.], [0., 0., 0.]], dtype=torch.float32)

        look_ahead_mask = generate_look_ahead_mask(inp.size(1))

        self.assertTrue(
            torch.equal(look_ahead_mask, exp)
        )

    def test_generate_mask(self):
        inp = torch.tensor([[1, 2, 0]], dtype=torch.long)
        targ = torch.tensor([[4, 0]], dtype=torch.long)
        enc_pad, dec_look_ahead, dec_pad = generate_mask(inp, targ)

        self.assertEqual(list(enc_pad.shape), [1, 1, 1, 3])
        self.assertEqual(list(dec_pad.shape), [1, 1, 1, 3])
        self.assertTrue(torch.equal(enc_pad, dec_pad))
        self.assertEqual(list(dec_look_ahead.shape), [1, 1, 2, 2])
        expected_look_ahead = torch.tensor([[[[0., 1.], [0., 1.]]]], dtype=torch.float32)
        self.assertTrue(torch.equal(dec_look_ahead, expected_look_ahead))


if __name__ == '__main__':
    unittest.main()
