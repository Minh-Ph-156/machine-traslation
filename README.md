# Transformer Machine Translation (EN → VI)

Mô hình dịch máy Anh – Việt viết từ đầu bằng PyTorch theo kiến trúc Transformer (Pre-LN), huấn luyện trên bộ dữ liệu IWSLT'15 En–Vi (~133k cặp câu).

## Điểm nổi bật

- Tự cài đặt toàn bộ kiến trúc Transformer: Multi-Head Attention, Positional Encoding, Padding/Look-Ahead Mask, Encoder/Decoder (Pre-LN) và Noam Learning Rate Scheduler.
- Tích hợp sẵn Label Smoothing, AdamW, Gradient Clipping và Early Stopping để hạn chế overfitting.
- Lưu log huấn luyện ra TensorBoard và CSV (`Loss`, `Accuracy`, `Perplexity`, `BLEU`).
- Hỗ trợ dịch bằng Greedy Search hoặc Beam Search, tự tách đoạn văn dài thành từng câu và chỉnh lại dấu câu sau khi dịch.
- Có sẵn unit test cho từng layer và integration test cho pipeline.

## Cấu trúc thư mục

```text
.
├── constant.py
├── download_data.py        # Tải và giải nén IWSLT'15 En-Vi
├── data.py                 # Tiền xử lý, tokenizer, DataLoader
├── trainer.py              # Vòng lặp train/val, tính BLEU, lưu checkpoint
├── train.py                # Chạy huấn luyện
├── predict.py              # Dịch câu/đoạn văn từ dòng lệnh hoặc file
├── requirements.txt
└── transformer/
    ├── model.py
    ├── optimizer.py
    ├── layers/             # Các thành phần của Transformer
    └── tests/              # Unit test & pipeline test
```

## Cài đặt

Cần Python 3.9+. Nếu máy có GPU, nên cài PyTorch bản CUDA tương ứng trước.

```bash
git clone <repo-url>
cd machine_transformer_last
pip install -r requirements.txt
```

## Cách chạy

### 1. Tải dữ liệu

```bash
python download_data.py
```

Dữ liệu sẽ được tải vào `data/iwslt15/` gồm tập train, validation (`tst2012`) và test (`tst2013`).

### 2. Huấn luyện

Cấu hình mặc định (`d_model=512`, `n=4`, `h=8`, `d_ff=1024`, `gelu`) chạy ổn trên GPU 6GB VRAM:

```bash
python train.py --epochs 15 --batch-size 64
```

Nếu muốn train tiếp từ checkpoint `.pt` mới nhất:

```bash
python train.py --resume --epochs 20
```

Xem biểu đồ quá trình train trên TensorBoard:

```bash
tensorboard --logdir runs
```

### 3. Dịch thử

Trọng số tốt nhất được lưu ở `checkpoints/best_model.pth`.

- Nhập câu trực tiếp trên terminal:
  ```bash
  python predict.py --beam-size 3
  ```
- Dịch nhanh một câu hoặc đoạn văn:
  ```bash
  python predict.py --text "Machine learning is changing the world." --beam-size 3
  ```
- Dịch nhiều câu từ file:
  ```bash
  python predict.py --test-path data/iwslt15/tst2013.en --num-samples 20 --beam-size 3
  ```

## Kết quả trên IWSLT'15 (tst2012)

Cấu hình: `d_model=512`, `n=4`, `h=8`, `d_ff=1024`, `gelu`, `dropout=0.1`, `label_smoothing=0.1`, `max_length=60`, `vocab=20k`.

| Epoch | Train Loss | Train PPL | Val Loss | Val Acc | Val PPL | Val BLEU (Greedy) |
| :---: | :--------: | :-------: | :------: | :-----: | :-----: | :---------------: |
| 1     | 5.5142     | 248.19    | 4.2540   | 40.06%  | 70.38   | 11.89             |
| 5     | 3.0173     | 20.44     | 3.2644   | 55.76%  | 26.16   | 24.86             |
| 10    | 2.6301     | 13.88     | **3.2066** | 57.02% | **24.69** | 26.24           |
| 11    | 2.5822     | 13.23     | 3.2179   | **57.30%** | 24.97 | **26.47**        |
| 15    | 2.4328     | 11.39     | 3.2655   | 57.15%  | 26.19   | 26.11             |

## Chạy test

```bash
python -m unittest discover -s transformer/tests -p "*_test.py" -v
```

