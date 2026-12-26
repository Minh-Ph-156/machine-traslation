import os
import sys
import re
import json
import argparse
import torch

from data import NMTDataset, pad_sequences
from transformer.model import Transformer
from transformer.layers.positional_mask import generate_mask
from constant import BOS, EOS, UTF_8


def get_candidate_score(candidate):
    return candidate[0]


def post_process_translation(text: str) -> str:
    """
    Hậu xử lý câu dịch:
    - Khử khoảng trắng thừa trước dấu câu (ví dụ: 'lạnh ,' -> 'lạnh,')
    - Khử khoảng trắng sau dấu mở ngoặc / nháy
    - Tự động viết hoa chữ cái đầu câu
    """
    text = re.sub(r'\s+([?.!,;:\"\'\)\]\}])', r'\1', text)
    text = re.sub(r'([\(\[\{\'\"])\s+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    sentences = re.split(r'([.!?]\s*)', text)
    capitalized = []
    for s in sentences:
        if s and not re.match(r'^[.!?]\s*$', s):
            s = s[0].upper() + s[1:]
        capitalized.append(s)
    return "".join(capitalized).strip()


def split_into_sentences(text: str):
    """
    Tách đoạn văn thành danh sách các câu đơn lẻ:
    Giúp dịch trọn vẹn cả đoạn văn dài mà không bị kẹt giới hạn max_length.
    """
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def translate_sentence_greedy(sentence, model, nmtdataset, max_length=60, device='cpu'):
    """Dịch câu đơn bằng Greedy Search (argmax từng bước)."""
    model.eval()
    inp_tokenizer = nmtdataset.inp_tokenizer
    targ_tokenizer = nmtdataset.targ_tokenizer

    processed = nmtdataset.preprocess_sentence(sentence, max_length)
    seqs = inp_tokenizer.texts_to_sequences([processed])
    encoder_input = torch.tensor(
        pad_sequences(seqs, max_length, inp_tokenizer.pad_idx),
        dtype=torch.long,
        device=device
    )

    start_token = targ_tokenizer.word2idx[BOS]
    end_token = targ_tokenizer.word2idx[EOS]
    decoder_input = torch.tensor([[start_token]], dtype=torch.long, device=device)
    specials = {BOS, EOS, "<pad>"}

    with torch.no_grad():
        for _ in range(max_length):
            enc_mask, look_ahead, dec_mask = generate_mask(encoder_input, decoder_input)
            logits = model(encoder_input, decoder_input, enc_mask, look_ahead, dec_mask)
            predicted_id = torch.argmax(logits[:, -1, :], dim=-1).item()

            if predicted_id == end_token:
                break
            decoder_input = torch.cat(
                [decoder_input, torch.tensor([[predicted_id]], device=device)],
                dim=1
            )

    words = []
    for token_id in decoder_input[0].tolist():
        word = targ_tokenizer.idx2word.get(token_id, "<unk>")
        if word not in specials:
            words.append(word)
    raw_translation = " ".join(words)
    return post_process_translation(raw_translation)


def translate_sentence_beam(sentence, model, nmtdataset, max_length=60, beam_size=3, device='cpu'):
    """
    Dịch câu đơn bằng Beam Search:
    Duy trì 'beam_size' nhánh có xác suất tích lũy cao nhất, giúp câu dịch tự nhiên
    và gắn kết ngữ cảnh tốt hơn so với Greedy Search.
    """
    model.eval()
    inp_tokenizer = nmtdataset.inp_tokenizer
    targ_tokenizer = nmtdataset.targ_tokenizer

    processed = nmtdataset.preprocess_sentence(sentence, max_length)
    seqs = inp_tokenizer.texts_to_sequences([processed])
    encoder_input = torch.tensor(
        pad_sequences(seqs, max_length, inp_tokenizer.pad_idx),
        dtype=torch.long,
        device=device
    )

    start_token = targ_tokenizer.word2idx[BOS]
    end_token = targ_tokenizer.word2idx[EOS]
    specials = {BOS, EOS, "<pad>"}

    candidates = [(0.0, [start_token])]
    completed = []

    with torch.no_grad():
        for _ in range(max_length):
            new_candidates = []
            all_ended = True

            for log_prob, tokens in candidates:
                if tokens[-1] == end_token:
                    completed.append((log_prob / (len(tokens) ** 0.7), tokens))
                    continue

                all_ended = False
                dec_in = torch.tensor([tokens], dtype=torch.long, device=device)
                enc_mask, look_ahead, dec_mask = generate_mask(encoder_input, dec_in)
                logits = model(encoder_input, dec_in, enc_mask, look_ahead, dec_mask)
                log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)

                topk_probs, topk_ids = torch.topk(log_probs, beam_size, dim=-1)
                for i in range(beam_size):
                    next_id = topk_ids[0, i].item()
                    next_prob = topk_probs[0, i].item()
                    new_candidates.append((log_prob + next_prob, tokens + [next_id]))

            if all_ended or not new_candidates:
                break

            new_candidates.sort(key=get_candidate_score, reverse=True)
            candidates = new_candidates[:beam_size]

    if not completed:
        completed = candidates

    completed.sort(key=get_candidate_score, reverse=True)
    best_tokens = completed[0][1]

    words = []
    for token_id in best_tokens:
        word = targ_tokenizer.idx2word.get(token_id, "<unk>")
        if word not in specials:
            words.append(word)
    raw_translation = " ".join(words)
    return post_process_translation(raw_translation)


def translate_text(text, model, nmtdataset, max_length=60, beam_size=1, device='cpu'):
    """
    Hàm dịch tổng hợp xử lý cả câu đơn lẫn đoạn văn dài:
    - Nếu là đoạn văn nhiều câu: tự động phân tách và dịch từng câu.
    - Nếu beam_size > 1: dùng Beam Search; ngược lại dùng Greedy Search.
    """
    sentences = split_into_sentences(text)
    translated_sentences = []

    for s in sentences:
        if beam_size > 1:
            trans = translate_sentence_beam(s, model, nmtdataset, max_length, beam_size, device)
        else:
            trans = translate_sentence_greedy(s, model, nmtdataset, max_length, device)
        if trans:
            translated_sentences.append(trans)

    return " ".join(translated_sentences)


def interactive_translation_loop(model, nmtdataset, max_length=60, beam_size=1, device='cpu'):
    """Giao diện dòng lệnh tương tác trực tiếp."""
    mode_name = f"beam (k={beam_size})" if beam_size > 1 else "greedy"
    print(f"Transformer MT (EN -> VI) | decoding: {mode_name}")
    print("Type English text to translate, or 'q' to quit.\n")

    while True:
        text = input("EN> ").strip()
        if not text:
            continue
        if text.lower() in ['exit', 'quit', 'q']:
            break

        translation = translate_text(text, model, nmtdataset, max_length, beam_size, device)
        print(f"VI> {translation}\n")


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Dự đoán / Dịch câu EN -> VI với Transformer MT")
    home_dir = os.getcwd()
    checkpoint_default = os.path.join(home_dir, 'checkpoints', 'best_model.pth')
    config_default = os.path.join(home_dir, 'checkpoints', 'model_config.json')

    parser.add_argument("--text", "-t", type=str, default=None,
                        help="Câu hoặc đoạn văn tiếng Anh cần dịch trực tiếp")
    parser.add_argument("--test-path", type=str, default=None,
                        help="Đường dẫn file .en chứa danh sách câu cần dịch theo lô")
    parser.add_argument("--checkpoint-path", default=checkpoint_default, type=str,
                        help="Đường dẫn file trọng số checkpoint (.pth hoặc .pt)")
    parser.add_argument("--config-path", default=config_default, type=str,
                        help="Đường dẫn file cấu hình model_config.json")
    parser.add_argument("--num-samples", default=15, type=int,
                        help="Số câu tối đa để dịch khi dùng --test-path")
    parser.add_argument("--beam-size", "-b", default=1, type=int,
                        help="Kích thước Beam Search (1 = Greedy Search, 3 hoặc 4 = Beam Search)")

    parser.add_argument("--d-model", default=512, type=int)
    parser.add_argument("--n", default=4, type=int)
    parser.add_argument("--h", default=8, type=int)
    parser.add_argument("--d-ff", default=1024, type=int)
    parser.add_argument("--activation", default='gelu', type=str)
    parser.add_argument("--dropout-rate", default=0.1, type=float)
    parser.add_argument("--eps", default=1e-6, type=float)
    parser.add_argument("--max-length", default=60, type=int)
    parser.add_argument("--input-lang", default='en', type=str)
    parser.add_argument("--target-lang", default='vi', type=str)
    parser.add_argument("--vocab-folder", default=os.path.join(home_dir, 'saved_vocab', 'transformer'), type=str)

    args = parser.parse_args()

    if os.path.isfile(args.config_path):
        with open(args.config_path, "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)
        args.d_model = saved_cfg.get("d_model", args.d_model)
        args.n = saved_cfg.get("n", args.n)
        args.h = saved_cfg.get("h", args.h)
        args.d_ff = saved_cfg.get("d_ff", args.d_ff)
        args.activation = saved_cfg.get("activation", args.activation)
        args.max_length = saved_cfg.get("max_length", args.max_length)
        print(f"Loaded config from {args.config_path} (d_model={args.d_model}, n={args.n}, d_ff={args.d_ff}, max_length={args.max_length})")

    if not os.path.isfile(args.checkpoint_path):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint_path}. Run train.py first.")

    nmtdataset = NMTDataset(args.input_lang, args.target_lang, args.vocab_folder)
    inp_tokenizer, targ_tokenizer = nmtdataset.inp_tokenizer, nmtdataset.targ_tokenizer
    if inp_tokenizer is None or targ_tokenizer is None:
        raise SystemExit(f"Vocab not found in {args.vocab_folder}. Run train.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transformer = Transformer(
        n=args.n, h=args.h,
        inp_vocab_size=len(inp_tokenizer.word2idx),
        targ_vocab_size=len(targ_tokenizer.word2idx),
        d_model=args.d_model, d_ff=args.d_ff,
        activation=args.activation,
        dropout_rate=args.dropout_rate,
        eps=args.eps
    )

    ckpt_data = torch.load(args.checkpoint_path, map_location=device, weights_only=True)
    if "model_state_dict" in ckpt_data:
        transformer.load_state_dict(ckpt_data["model_state_dict"])
    else:
        transformer.load_state_dict(ckpt_data)

    transformer.to(device)
    transformer.eval()
    print(f"Loaded weights from {args.checkpoint_path}\n")

    if args.text is not None:
        translation = translate_text(args.text, transformer, nmtdataset, args.max_length, args.beam_size, device)
        print(f"EN: {args.text}")
        print(f"VI: {translation}\n")

    elif args.test_path is not None and os.path.isfile(args.test_path):
        print(f"Translating {args.num_samples} sentences from {args.test_path}...\n")
        inp_lines = []
        with open(args.test_path, 'r', encoding=UTF_8) as f:
            for line in f:
                if len(inp_lines) >= args.num_samples:
                    break
                cleaned = line.strip()
                if cleaned:
                    inp_lines.append(cleaned)

        for i, line in enumerate(inp_lines):
            translation = translate_text(line, transformer, nmtdataset, args.max_length, args.beam_size, device)
            print(f"[{i+1}] EN: {line}")
            print(f"    VI: {translation}\n")

    else:
        interactive_translation_loop(transformer, nmtdataset, args.max_length, args.beam_size, device)
