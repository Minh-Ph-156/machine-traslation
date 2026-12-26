import math
import torch


def positional_encoding(position, d_model):
    """Sinusoidal positional encoding, shape (1, position, d_model)."""
    pe = torch.zeros((1, position, d_model), dtype=torch.float32)
    for pos in range(position):
        for i in range(0, d_model, 2):
            angle = pos / (10000.0 ** (i / float(d_model)))
            pe[0, pos, i] = math.sin(angle)
            if i + 1 < d_model:
                pe[0, pos, i + 1] = math.cos(angle)
    return pe
