import torch.nn as nn


def point_wise_feed_forward_network(d_model, d_ff, activation='relu', dropout_rate=0.1):
    """Feed-forward network với dropout giữa 2 linear layers.

    Thêm dropout tại đây là kỹ thuật regularization tiêu chuẩn trong Transformer,
    giúp ngăn hidden layer quá chuyên biệt hóa cho training data.
    """
    act = nn.GELU() if activation == 'gelu' else nn.ReLU()
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        act,
        nn.Dropout(dropout_rate),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout_rate),
    )
