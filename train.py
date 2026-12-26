import os
import sys
import json
import argparse
import torch
from data import NMTDataset
from transformer.model import Transformer
from transformer.optimizer import CustomLearningRateScheduler
from trainer import Trainer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện Transformer MT EN -> VI với các kỹ thuật chống Overfitting")
    home_dir = os.getcwd()
    parser.add_argument('--input-lang', type=str, default='en')
    parser.add_argument('--target-lang', type=str, default='vi')

    parser.add_argument('--input-path', type=str, default='data/iwslt15/train.en',
                        help='Đường dẫn file train tiếng Anh')
    parser.add_argument('--target-path', type=str, default='data/iwslt15/train.vi',
                        help='Đường dẫn file train tiếng Việt')
    parser.add_argument('--val-input-path', type=str, default='data/iwslt15/tst2012.en',
                        help='Đường dẫn file validation tiếng Anh')
    parser.add_argument('--val-target-path', type=str, default='data/iwslt15/tst2012.vi',
                        help='Đường dẫn file validation tiếng Việt')

    parser.add_argument("--vocab-folder", default=os.path.join(home_dir, 'saved_vocab', 'transformer'), type=str)
    parser.add_argument("--checkpoint-folder", default=os.path.join(home_dir, 'checkpoints'), type=str)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--max-length", default=60, type=int)

    parser.add_argument("--num-examples", default=-1, type=int,
                        help="Số cặp câu train (-1 hoặc 0 để dùng tất cả ~133k câu)")
    parser.add_argument("--val-examples", default=-1, type=int,
                        help="Số cặp câu validation (-1 hoặc 0 để dùng tất cả)")

    parser.add_argument("--overwrite-vocab", action='store_true', default=True,
                        help="Tạo mới lại từ điển vocab theo dataset (mặc định: bật)")
    parser.add_argument("--no-overwrite-vocab", dest='overwrite_vocab', action='store_false',
                        help="Tái sử dụng từ điển vocab đã lưu nếu có")
    parser.add_argument("--max-vocab-size", default=20000, type=int,
                        help="Giới hạn kích thước từ điển")
    parser.add_argument("--min-freq", default=2, type=int,
                        help="Tần suất xuất hiện tối thiểu để đưa từ vào vocab")

    parser.add_argument("--d-model", default=512, type=int)
    parser.add_argument("--n", default=4, type=int)
    parser.add_argument("--h", default=8, type=int)
    parser.add_argument("--d-ff", default=1024, type=int)
    parser.add_argument("--activation", default='gelu', type=str)

    parser.add_argument("--dropout-rate", default=0.1, type=float)
    parser.add_argument("--eps", default=1e-6, type=float, help='LayerNorm epsilon')
    parser.add_argument("--warmup-steps", default=4000, type=int)

    parser.add_argument("--label-smoothing", default=0.1, type=float)
    parser.add_argument("--grad-clip", default=1.0, type=float)
    parser.add_argument("--patience", default=10, type=int)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument('--tensorboard', action='store_true', default=True,
                        help='Ghi log TensorBoard (mặc định: bật)')
    parser.add_argument('--no-tensorboard', dest='tensorboard', action='store_false',
                        help='Tắt ghi log TensorBoard')

    parser.add_argument("--resume", action='store_true', help='Tiếp tục từ checkpoint .pt mới nhất')
    args = parser.parse_args()

    print("Training config:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    nmtdataset = NMTDataset(
        inp_lang=args.input_lang,
        targ_lang=args.target_lang,
        vocab_folder=args.vocab_folder,
        overwrite_vocab=args.overwrite_vocab,
        max_vocab_size=args.max_vocab_size,
        min_freq=args.min_freq
    )

    train_loader, val_loader = nmtdataset.build_dataset(
        inp_path=args.input_path,
        targ_path=args.target_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_examples=args.num_examples,
        val_inp_path=args.val_input_path,
        val_targ_path=args.val_target_path,
        val_examples=args.val_examples
    )

    inp_vocab_size = len(nmtdataset.inp_tokenizer.word2idx)
    targ_vocab_size = len(nmtdataset.targ_tokenizer.word2idx)
    print(f"\nVocab size - EN: {inp_vocab_size:,}, VI: {targ_vocab_size:,}")

    transformer = Transformer(
        n=args.n, h=args.h, inp_vocab_size=inp_vocab_size, targ_vocab_size=targ_vocab_size,
        d_model=args.d_model, d_ff=args.d_ff, activation=args.activation,
        dropout_rate=args.dropout_rate, eps=args.eps)

    total_params = 0
    for p in transformer.parameters():
        total_params += p.numel()
    print(f"Total parameters: {total_params:,}")

    os.makedirs(args.checkpoint_folder, exist_ok=True)
    config_path = os.path.join(args.checkpoint_folder, "model_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "d_model": args.d_model,
            "n": args.n,
            "h": args.h,
            "d_ff": args.d_ff,
            "activation": args.activation,
            "dropout_rate": args.dropout_rate,
            "eps": args.eps,
            "max_length": args.max_length,
            "input_lang": args.input_lang,
            "target_lang": args.target_lang,
            "vocab_folder": args.vocab_folder
        }, f, indent=4)
    print(f"Saved model config to {config_path}")

    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=1.0,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=args.weight_decay
    )
    scheduler = CustomLearningRateScheduler(optimizer, args.d_model, args.warmup_steps)

    trainer = Trainer(
        transformer, optimizer, args.epochs, args.checkpoint_folder,
        scheduler=scheduler, resume=args.resume,
        label_smoothing=args.label_smoothing,
        grad_clip=args.grad_clip,
        patience=args.patience,
        tensorboard=args.tensorboard,
        targ_tokenizer=nmtdataset.targ_tokenizer,
        max_length=args.max_length
    )
    trainer.fit(train_loader, val_loader)

    best_model_path = os.path.join(args.checkpoint_folder, "best_model.pth")
    if os.path.isfile(best_model_path):
        print(f"\nTraining finished. Best model saved to {best_model_path}")
        print("Run `python predict.py` to translate.\n")

        if sys.stdin.isatty():
            ask = input("Translate interactively now? [Y/n]: ").strip().lower()
            if ask not in ['n', 'no']:
                from predict import interactive_translation_loop
                transformer.load_state_dict(torch.load(best_model_path, map_location=trainer.device, weights_only=True))
                interactive_translation_loop(transformer, nmtdataset, max_length=args.max_length, beam_size=1, device=trainer.device)

