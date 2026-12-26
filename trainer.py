import os
import csv
import math
import datetime
import torch
import torch.nn as nn
from transformer.layers.positional_mask import generate_mask
from constant import BOS, EOS


class Trainer:
    """
    Trainer cho Transformer MT (EN -> VI).

    Kỹ thuật chống overfitting được tích hợp:
      - Label Smoothing Cross-Entropy (tham số label_smoothing)
      - Gradient Clipping              (tham số grad_clip)
      - Early Stopping                 (tham số patience)
      - AdamW + warmup scheduler       (được truyền từ ngoài)

    TensorBoard:
      - Bật bằng cách truyền tensorboard=True
      - Log dir: runs/exp_<YYYYMMDD_HHMMSS>/
      - Mỗi epoch ghi Loss/train, Loss/val, Accuracy/train, Accuracy/val
      - Đồng thời lưu kết quả mỗi epoch vào file CSV cùng thư mục
    """

    def __init__(
        self,
        model,
        optimizer,
        epochs,
        checkpoint_folder,
        scheduler=None,
        resume=False,
        label_smoothing=0.1,
        grad_clip=1.0,
        patience=10,
        tensorboard=True,
        targ_tokenizer=None,
        max_length=60,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epochs = epochs
        self.checkpoint_folder = checkpoint_folder
        self.resume = resume
        self.patience = patience
        self.grad_clip = grad_clip
        self.targ_tokenizer = targ_tokenizer
        self.max_length = max_length

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=0,
            label_smoothing=label_smoothing,
        )

        self.writer = None
        self.log_dir = None
        self.csv_path = None

        if tensorboard:
            self._init_tensorboard()

    def _init_tensorboard(self):
        """Khởi tạo SummaryWriter và tạo file CSV để lưu lịch sử epoch."""
        from torch.utils.tensorboard import SummaryWriter

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join("runs", f"exp_{timestamp}")
        os.makedirs(self.log_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir=self.log_dir)

        self.csv_path = os.path.join(self.log_dir, "epoch_results.csv")
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc", "train_ppl",
                "val_loss", "val_acc", "val_ppl", "val_bleu"
            ])

        print(f"TensorBoard log dir: {os.path.abspath(self.log_dir)}")
        print(f"Epoch metrics CSV:   {os.path.abspath(self.csv_path)}")

    def _log_epoch(self, epoch, train_loss, train_acc, train_ppl, val_loss=None, val_acc=None, val_ppl=None, val_bleu=None):
        """Ghi metrics vào TensorBoard và CSV sau mỗi epoch."""
        step = epoch + 1

        if self.writer is not None:
            self.writer.add_scalar("Loss/train", train_loss, step)
            if val_loss is not None:
                self.writer.add_scalar("Loss/val", val_loss, step)

            self.writer.add_scalar("Token_Accuracy/train", train_acc, step)
            self.writer.add_scalar("Accuracy/train", train_acc, step)
            if val_acc is not None:
                self.writer.add_scalar("Token_Accuracy/val", val_acc, step)
                self.writer.add_scalar("Accuracy/val", val_acc, step)

            self.writer.add_scalar("Perplexity/train", train_ppl, step)
            if val_ppl is not None:
                self.writer.add_scalar("Perplexity/val", val_ppl, step)

            if val_bleu is not None:
                self.writer.add_scalar("BLEU/val", val_bleu, step)

            self.writer.flush()

        if self.csv_path is not None:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    step,
                    f"{train_loss:.6f}",
                    f"{train_acc:.6f}",
                    f"{train_ppl:.2f}",
                    f"{val_loss:.6f}" if val_loss is not None else "",
                    f"{val_acc:.6f}" if val_acc is not None else "",
                    f"{val_ppl:.2f}" if val_ppl is not None else "",
                    f"{val_bleu:.2f}" if val_bleu is not None else "",
                ])

    def cal_acc(self, real, pred):
        """Token-level accuracy, bỏ qua padding (index 0)."""
        pred_ids = torch.argmax(pred, dim=-1)
        mask = real != 0
        correct = torch.logical_and(mask, real == pred_ids).sum().float()
        total = mask.sum().float()
        return correct / total if total > 0 else torch.tensor(0.0, device=real.device)

    def loss_function(self, real, pred):
        return self.criterion(pred.reshape(-1, pred.size(-1)), real.reshape(-1))

    def _forward(self, inp, tar):
        inp = inp.to(self.device)
        tar = tar.to(self.device)
        tar_inp = tar[:, :-1]
        tar_real = tar[:, 1:]
        enc_mask, look_ahead_mask, dec_mask = generate_mask(inp, tar_inp)
        preds = self.model(inp, tar_inp, enc_mask, look_ahead_mask, dec_mask)
        loss = self.loss_function(tar_real, preds)
        return loss, self.cal_acc(tar_real, preds)

    def train_step(self, inp, tar):
        self.model.train()
        self.optimizer.zero_grad()

        loss, acc = self._forward(inp, tar)
        loss.backward()

        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return loss.item(), acc.item()

    @torch.no_grad()
    def evaluate(self, data):
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        n = 0
        for inp, tar in data:
            loss, acc = self._forward(inp, tar)
            total_loss += loss.item()
            total_acc += acc.item()
            n += 1
        return total_loss / max(n, 1), total_acc / max(n, 1)

    @torch.no_grad()
    def calculate_bleu(self, val_loader):
        """Tính Corpus BLEU Score trên tập validation bằng Greedy Decoding từng câu."""
        if self.targ_tokenizer is None:
            return None

        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

        self.model.eval()
        start_token = self.targ_tokenizer.word2idx.get(BOS, 2)
        end_token = self.targ_tokenizer.word2idx.get(EOS, 3)
        idx2word = self.targ_tokenizer.idx2word
        specials = {BOS, EOS, "<pad>"}

        hypotheses = []
        references = []

        for inp, tar in val_loader:
            inp = inp.to(self.device)
            tar = tar.to(self.device)
            batch_size = inp.size(0)

            for i in range(batch_size):
                ref_words = []
                for idx in tar[i].tolist():
                    word = idx2word.get(idx, "")
                    if word and word not in specials:
                        ref_words.append(word)
                references.append([ref_words])

                enc_input = inp[i : i + 1]
                decoder_input = torch.tensor([[start_token]], dtype=torch.long, device=self.device)

                for _ in range(self.max_length):
                    enc_mask, look_ahead_mask, dec_mask = generate_mask(enc_input, decoder_input)
                    preds = self.model(enc_input, decoder_input, enc_mask, look_ahead_mask, dec_mask)
                    next_token = torch.argmax(preds[:, -1, :], dim=-1).item()
                    if next_token == end_token:
                        break
                    next_tensor = torch.tensor([[next_token]], dtype=torch.long, device=self.device)
                    decoder_input = torch.cat([decoder_input, next_tensor], dim=1)

                hyp_words = []
                for idx in decoder_input[0].tolist():
                    word = idx2word.get(idx, "")
                    if word and word not in specials:
                        hyp_words.append(word)
                hypotheses.append(hyp_words)

        smooth = SmoothingFunction().method1
        bleu = corpus_bleu(references, hypotheses, smoothing_function=smooth) * 100.0
        return bleu

    def save_checkpoint(self, filepath):
        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(state, filepath)

    def load_checkpoint(self, filepath):
        ckpt = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    def get_latest_checkpoint(self):
        if not os.path.exists(self.checkpoint_folder):
            return None
        files = []
        for f in os.listdir(self.checkpoint_folder):
            if f.endswith(".pt"):
                files.append(os.path.join(self.checkpoint_folder, f))
        if not files:
            return None
        return max(files, key=os.path.getmtime)

    def fit(self, train_data, val_data=None):
        print(f"Start training on {self.device} (epochs={self.epochs}, label_smoothing={self.criterion.label_smoothing}, grad_clip={self.grad_clip}, patience={self.patience})")
        if self.log_dir:
            print(f"Logging to {os.path.abspath(self.log_dir)}")

        os.makedirs(self.checkpoint_folder, exist_ok=True)

        if self.resume:
            latest = self.get_latest_checkpoint()
            if latest:
                self.load_checkpoint(latest)
                print(f"Restored checkpoint: {latest}")

        best_val_loss = float("inf")
        no_improve_count = 0

        for epoch in range(self.epochs):
            ep_loss, ep_acc, n = 0.0, 0.0, 0
            for inp, tar in train_data:
                loss_val, acc_val = self.train_step(inp, tar)
                ep_loss += loss_val
                ep_acc += acc_val
                n += 1
            ep_loss /= max(n, 1)
            ep_acc /= max(n, 1)
            train_ppl = math.exp(min(ep_loss, 20.0))

            val_loss, val_acc, val_ppl, val_bleu = None, None, None, None
            if val_data is not None:
                val_loss, val_acc = self.evaluate(val_data)
                val_ppl = math.exp(min(val_loss, 20.0))
                if self.targ_tokenizer is not None:
                    val_bleu = self.calculate_bleu(val_data)

            msg = f"Epoch {epoch + 1}/{self.epochs}  Loss {ep_loss:.4f}  Acc {ep_acc:.4f}  PPL {train_ppl:.2f}"
            if val_loss is not None:
                msg += f" | Val Loss {val_loss:.4f}  Acc {val_acc:.4f}  PPL {val_ppl:.2f}"
                if val_bleu is not None:
                    msg += f"  BLEU {val_bleu:.2f}"
            print(msg)

            self._log_epoch(epoch, ep_loss, ep_acc, train_ppl, val_loss, val_acc, val_ppl, val_bleu)

            monitor = val_loss if val_loss is not None else ep_loss
            if monitor < best_val_loss:
                best_val_loss = monitor
                no_improve_count = 0
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.checkpoint_folder, "best_model.pth"),
                )
                print(f"  -> saved best model (val_loss={monitor:.4f})")
            else:
                no_improve_count += 1
                print(f"  -> no improvement ({no_improve_count}/{self.patience})")
                if no_improve_count >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            if (epoch + 1) % 5 == 0:
                ckpt_path = os.path.join(
                    self.checkpoint_folder, f"ckpt_epoch_{epoch + 1}.pt"
                )
                self.save_checkpoint(ckpt_path)
                print(f"  -> saved checkpoint: {ckpt_path}")

        print("Training done.")
        if self.writer is not None:
            self.writer.close()
            print("View logs with: tensorboard --logdir runs")
