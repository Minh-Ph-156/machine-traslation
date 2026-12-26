import torch


def generate_padding_mask(inp):
    """(batch, seq) -> (batch, 1, 1, seq); 1.0 tại vị trí padding (id = 0)."""
    return (inp == 0).float().unsqueeze(1).unsqueeze(2)


def generate_look_ahead_mask(inp_len, device=None):
    """(inp_len, inp_len) tam giác trên: che các token tương lai."""
    return torch.triu(torch.ones(inp_len, inp_len, device=device), diagonal=1)


def generate_mask(inp, targ):
    encoder_padding_mask = generate_padding_mask(inp)
    decoder_padding_mask = generate_padding_mask(inp)
    look_ahead = generate_look_ahead_mask(targ.shape[1], device=targ.device)
    decoder_look_ahead_mask = torch.maximum(look_ahead, generate_padding_mask(targ))
    return encoder_padding_mask, decoder_look_ahead_mask, decoder_padding_mask
