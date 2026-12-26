import unittest
import torch
from transformer.model import Transformer
from transformer.layers.positional_mask import generate_mask

d_model = 512
h = 8
n = 6
batch_size = 4
inp_vocab_size = 8000
out_vocab_size = 10000
encoder_in_length = 100
decoder_in_length = 200
d_ff = 2048
activation = 'relu'

encoder_in = torch.randint(0, inp_vocab_size, (batch_size, encoder_in_length), dtype=torch.long)
decoder_in = torch.randint(0, out_vocab_size, (batch_size, decoder_in_length), dtype=torch.long)

transformer = Transformer(
    n, h, inp_vocab_size, out_vocab_size, d_model, d_ff, activation
)


class TransformerTest(unittest.TestCase):
    def test_call(self):
        out = transformer(encoder_in, decoder_in, None, None, None)

        self.assertEqual(
            list(out.shape),
            [batch_size, decoder_in_length, out_vocab_size]
        )


class CausalityTest(unittest.TestCase):
    """Đổi token TƯƠNG LAI của decoder không được làm đổi output ở các vị trí trước đó."""

    def test_no_future_leak(self):
        torch.manual_seed(0)
        m = Transformer(2, 2, 50, 60, 32, 64, 'relu')
        m.eval()
        enc = torch.randint(1, 50, (2, 7))
        dec = torch.randint(1, 60, (2, 6))
        dec2 = dec.clone()
        dec2[:, 4:] = torch.randint(1, 60, (2, 2))
        with torch.no_grad():
            m1 = generate_mask(enc, dec)
            o1 = m(enc, dec, *m1)
            m2 = generate_mask(enc, dec2)
            o2 = m(enc, dec2, *m2)
        self.assertTrue(torch.allclose(o1[:, :4], o2[:, :4], atol=1e-5))

    def test_padding_is_ignored(self):
        torch.manual_seed(0)
        m = Transformer(2, 2, 50, 60, 32, 64, 'relu')
        m.eval()
        enc = torch.randint(1, 50, (1, 5))
        enc_pad = torch.cat([enc, torch.zeros(1, 3, dtype=torch.long)], dim=1)
        dec = torch.randint(1, 60, (1, 4))
        with torch.no_grad():
            a = m(enc, dec, *generate_mask(enc, dec))
            b = m(enc_pad, dec, *generate_mask(enc_pad, dec))
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


if __name__ == '__main__':
    unittest.main()
