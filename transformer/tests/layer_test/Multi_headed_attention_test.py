import unittest
import torch
from transformer.layers.Multi_headed_attention import MultiHeadAttention

d_model = 512
h = 8
batch_size = 64
q_length = 100
k_length = 200
v_length = 200

multiHeadAttention = MultiHeadAttention(d_model, h)

x = torch.tensor([
    [0., 1., 2., 2., 5., 1.],
    [2., 2., 4., 2., 0., 3.],
    [0., 2., 4., 2., 1., 2.],
], dtype=torch.float32)


class MultiHeadAttentionTest(unittest.TestCase):
    def test_scaled_dot_product_attention(self):
        out, attention_weights = multiHeadAttention.scaled_dot_product_attention(x, x, x)
        self.assertEqual(
            list(attention_weights.shape),
            [x.shape[0], x.shape[0]]
        )

        self.assertEqual(
            list(out.shape),
            list(x.shape)
        )

    def test_splitting_head(self):
        qw = torch.ones((batch_size, q_length, d_model))
        xs = multiHeadAttention.splitting_head(qw)
        self.assertEqual(
            list(xs.shape),
            [batch_size, h, q_length, d_model // h]
        )

    def test_call(self):
        q = torch.ones((batch_size, q_length, d_model))
        k = torch.ones((batch_size, k_length, d_model))
        v = torch.ones((batch_size, v_length, d_model))
        final, attention_weights = multiHeadAttention(q, k, v)

        self.assertEqual(
            list(final.shape),
            [batch_size, q_length, d_model]
        )

        self.assertEqual(
            list(attention_weights.shape),
            [batch_size, h, q_length, k_length]
        )


if __name__ == '__main__':
    unittest.main()
