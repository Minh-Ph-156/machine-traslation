import io
import os
import re
import html
import pickle
from collections import Counter
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from constant import BOS, EOS, UTF_8

class SimpleTokenizer:
    """Tokenizer dạng word-level hỗ trợ lọc từ hiếm (min_freq) và giới hạn từ điển (max_vocab_size)."""
    def __init__(self, max_vocab_size=None, min_freq=1):
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.word2idx = {"<pad>": 0, "<unk>": 1}
        self.idx2word = {0: "<pad>", 1: "<unk>"}
        self.pad_idx = 0
        self.unk_idx = 1

    def fit_on_texts(self, texts):
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        valid_words = []
        for word, count in counter.most_common():
            if count >= self.min_freq and word not in self.word2idx:
                valid_words.append(word)

        if self.max_vocab_size:
            max_new_words = max(self.max_vocab_size - len(self.word2idx), 0)
            valid_words = valid_words[:max_new_words]

        for word in valid_words:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            seq = []
            for word in text.split():
                token_idx = self.word2idx.get(word, self.unk_idx)
                seq.append(token_idx)
            sequences.append(seq)
        return sequences

def pad_sequences(sequences, maxlen, pad_idx=0):
    padded = []
    for seq in sequences:
        if len(seq) < maxlen:
            seq = seq + [pad_idx] * (maxlen - len(seq))
        else:
            seq = seq[:maxlen]
        padded.append(seq)
    return np.array(padded, dtype=np.int64)


class NMTDataset:
    def __init__(self, inp_lang, targ_lang, vocab_folder, overwrite_vocab=False, max_vocab_size=20000, min_freq=2):
        self.inp_lang = inp_lang
        self.targ_lang = targ_lang
        self.vocab_folder = vocab_folder
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.inp_tokenizer_path = os.path.join(self.vocab_folder, '{}_tokenizer.pickle'.format(self.inp_lang))
        self.targ_tokenizer_path = os.path.join(self.vocab_folder, '{}_tokenizer.pickle'.format(self.targ_lang))

        self.inp_tokenizer = None
        self.targ_tokenizer = None

        if not overwrite_vocab:
            if os.path.isfile(self.inp_tokenizer_path):
                with open(self.inp_tokenizer_path, 'rb') as handle:
                    self.inp_tokenizer = pickle.load(handle)

            if os.path.isfile(self.targ_tokenizer_path):
                with open(self.targ_tokenizer_path, 'rb') as handle:
                    self.targ_tokenizer = pickle.load(handle)

    def preprocess_sentence(self, w, max_length):
        w = html.unescape(w)
        w = html.unescape(w)
        w = w.lower().strip()
        w = re.sub(r"([?.!,_\"()-])", r" \1 ", w)
        w = re.sub(r"\s+", " ", w).strip()
        words = w.split()[:max(max_length - 2, 0)]
        w = " ".join(words)
        return f"{BOS} {w} {EOS}"

    def build_tokenizer(self, lang_tokenizer, lang):
        if not lang_tokenizer:
            lang_tokenizer = SimpleTokenizer(max_vocab_size=self.max_vocab_size, min_freq=self.min_freq)
        lang_tokenizer.fit_on_texts(lang)
        return lang_tokenizer

    def tokenize(self, lang_tokenizer, lang, max_length):
        tensor = lang_tokenizer.texts_to_sequences(lang)
        tensor = pad_sequences(tensor, maxlen=max_length, pad_idx=lang_tokenizer.pad_idx)
        return tensor

    def display_samples(self, num_of_pairs, inp_lines, targ_lines):
        for i in range(min(num_of_pairs, len(inp_lines))):
            print('--> {}:'.format(i + 1))
            print('Input: ', inp_lines[i])
            print('Target: ', targ_lines[i])

    def load_parallel_lines(self, inp_path, targ_path, num_examples=None):
        """Đọc song song 2 file cùng lúc để đảm bảo không bao giờ bị lệch câu."""
        inp_lines, targ_lines = [], []
        with io.open(inp_path, encoding=UTF_8) as f_inp, \
             io.open(targ_path, encoding=UTF_8) as f_targ:
            for inp_line, targ_line in zip(f_inp, f_targ):
                inp_clean = inp_line.strip()
                targ_clean = targ_line.strip()
                if len(inp_clean) > 1 and len(targ_clean) > 1:
                    inp_lines.append(inp_clean)
                    targ_lines.append(targ_clean)
                    if num_examples is not None and num_examples > 0 and len(inp_lines) >= num_examples:
                        break
        return inp_lines, targ_lines

    def load_dataset(self, inp_path, targ_path, max_length, num_examples):
        raw_inp_lines, raw_targ_lines = self.load_parallel_lines(inp_path, targ_path, num_examples)

        inp_lines = []
        targ_lines = []
        for raw_inp, raw_targ in zip(raw_inp_lines, raw_targ_lines):
            processed_inp = self.preprocess_sentence(raw_inp, max_length)
            processed_targ = self.preprocess_sentence(raw_targ, max_length)
            inp_lines.append(processed_inp)
            targ_lines.append(processed_targ)

        self.display_samples(3, inp_lines, targ_lines)

        self.inp_tokenizer = self.build_tokenizer(self.inp_tokenizer, inp_lines)
        inp_tensor = self.tokenize(self.inp_tokenizer, inp_lines, max_length)

        self.targ_tokenizer = self.build_tokenizer(self.targ_tokenizer, targ_lines)
        targ_tensor = self.tokenize(self.targ_tokenizer, targ_lines, max_length)

        os.makedirs(self.vocab_folder, exist_ok=True)
        with open(self.inp_tokenizer_path, 'wb') as handle:
            pickle.dump(self.inp_tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open(self.targ_tokenizer_path, 'wb') as handle:
            pickle.dump(self.targ_tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

        return inp_tensor, targ_tensor

    def build_dataset(self, inp_path, targ_path, batch_size, max_length,
                      num_examples=None, val_inp_path=None, val_targ_path=None, val_examples=None):
        inp_tensor_train, targ_tensor_train = self.load_dataset(inp_path, targ_path, max_length, num_examples)

        if val_inp_path and val_targ_path:
            raw_val_inp_lines, raw_val_targ_lines = self.load_parallel_lines(val_inp_path, val_targ_path, val_examples)
            val_inp_lines = []
            val_targ_lines = []
            for raw_inp, raw_targ in zip(raw_val_inp_lines, raw_val_targ_lines):
                processed_inp = self.preprocess_sentence(raw_inp, max_length)
                processed_targ = self.preprocess_sentence(raw_targ, max_length)
                val_inp_lines.append(processed_inp)
                val_targ_lines.append(processed_targ)

            inp_tensor_val = self.tokenize(self.inp_tokenizer, val_inp_lines, max_length)
            targ_tensor_val = self.tokenize(self.targ_tokenizer, val_targ_lines, max_length)
            print(f"Loaded separate validation set: {len(inp_tensor_val)} pairs.")
        else:
            inp_tensor_train, inp_tensor_val, targ_tensor_train, targ_tensor_val = train_test_split(
                inp_tensor_train, targ_tensor_train, test_size=0.2, random_state=42)
            print(f"Split train/val: {len(inp_tensor_train)} train, {len(inp_tensor_val)} val.")

        train_dataset = TensorDataset(torch.tensor(inp_tensor_train, dtype=torch.long),
                                      torch.tensor(targ_tensor_train, dtype=torch.long))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_dataset = TensorDataset(torch.tensor(inp_tensor_val, dtype=torch.long),
                                    torch.tensor(targ_tensor_val, dtype=torch.long))
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader


if __name__ == '__main__':
    dataset_manager = NMTDataset('en', 'vi', os.path.join(os.getcwd(), 'saved_vocab', 'transformer'), overwrite_vocab=True)
    train_loader, val_loader = dataset_manager.build_dataset(
        inp_path='data/iwslt15/train.en',
        targ_path='data/iwslt15/train.vi',
        batch_size=32,
        max_length=40,
        num_examples=1000,
        val_inp_path='data/iwslt15/tst2012.en',
        val_targ_path='data/iwslt15/tst2012.vi'
    )
    print("Inp vocab:", len(dataset_manager.inp_tokenizer.word2idx))
    print("Targ vocab:", len(dataset_manager.targ_tokenizer.word2idx))
