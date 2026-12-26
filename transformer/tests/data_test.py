import pathlib
import tempfile
import unittest
import numpy as np
from data import NMTDataset, SimpleTokenizer, pad_sequences

max_length = 10


class SimpleTokenizerTest(unittest.TestCase):
    def test_fit_min_freq_and_max_vocab_size(self):
        tokenizer = SimpleTokenizer(max_vocab_size=4, min_freq=2)
        tokenizer.fit_on_texts([
            'hello world hello',
            'hello python world',
            'rareword',
        ])

        self.assertEqual(tokenizer.word2idx['<pad>'], 0)
        self.assertEqual(tokenizer.word2idx['<unk>'], 1)
        self.assertEqual(len(tokenizer.word2idx), 4)
        self.assertIn('hello', tokenizer.word2idx)
        self.assertIn('world', tokenizer.word2idx)
        self.assertNotIn('rareword', tokenizer.word2idx)
        self.assertNotIn('python', tokenizer.word2idx)

        seqs = tokenizer.texts_to_sequences(['hello rareword world'])
        self.assertEqual(
            seqs,
            [[tokenizer.word2idx['hello'], tokenizer.unk_idx, tokenizer.word2idx['world']]]
        )


class PadSequencesTest(unittest.TestCase):
    def test_pad_and_truncate(self):
        padded = pad_sequences([[1, 2], [3, 4, 5, 6]], maxlen=3, pad_idx=0)
        expected = np.array([[1, 2, 0], [3, 4, 5]], dtype=np.int64)
        self.assertEqual(padded.dtype, np.int64)
        self.assertTrue(np.array_equal(padded, expected))


class NMTDatasetTest(unittest.TestCase):
    def test_preprocess_sentence(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            nmtdataset = NMTDataset('en', 'vi', tmp_dir)
            self.assertEqual(
                nmtdataset.preprocess_sentence('I love you', max_length),
                '<start> i love you <end>'
            )
            self.assertEqual(
                nmtdataset.preprocess_sentence('It&apos;s good!', max_length),
                "<start> it's good ! <end>"
            )
            self.assertEqual(
                nmtdataset.preprocess_sentence('one two three four', 4),
                '<start> one two <end>'
            )

    def test_build_dataset_with_auto_split_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = pathlib.Path(tmp_dir)
            en_path = root / 'train.en'
            vi_path = root / 'train.vi'
            vocab_dir = root / 'vocab'

            en_lines = [
                'hello world',
                'i love you',
                'good morning',
                'hello friend',
                'see you soon',
                'thank you very much',
            ]
            vi_lines = [
                'xin chao the gioi',
                'toi yeu ban',
                'chao buoi sang',
                'xin chao ban',
                'hen gap lai',
                'cam on ban rat nhieu',
            ]
            en_path.write_text('\n'.join(en_lines) + '\n', encoding='utf-8')
            vi_path.write_text('\n'.join(vi_lines) + '\n', encoding='utf-8')

            dataset = NMTDataset('en', 'vi', str(vocab_dir), overwrite_vocab=True, min_freq=1)
            train_loader, val_loader = dataset.build_dataset(
                inp_path=str(en_path),
                targ_path=str(vi_path),
                batch_size=2,
                max_length=8,
            )

            self.assertEqual(len(train_loader.dataset), 4)
            self.assertEqual(len(val_loader.dataset), 2)

            inp_batch, targ_batch = next(iter(train_loader))
            self.assertEqual(list(inp_batch.shape), [2, 8])
            self.assertEqual(list(targ_batch.shape), [2, 8])
            self.assertEqual(inp_batch.numpy().dtype, np.int64)
            self.assertEqual(targ_batch.numpy().dtype, np.int64)

            reloaded = NMTDataset('en', 'vi', str(vocab_dir), overwrite_vocab=False)
            self.assertIsNotNone(reloaded.inp_tokenizer)
            self.assertIsNotNone(reloaded.targ_tokenizer)
            self.assertEqual(reloaded.inp_tokenizer.word2idx, dataset.inp_tokenizer.word2idx)
            self.assertEqual(reloaded.targ_tokenizer.word2idx, dataset.targ_tokenizer.word2idx)

    def test_build_dataset_with_separate_val(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = pathlib.Path(tmp_dir)
            train_en = root / 'train.en'
            train_vi = root / 'train.vi'
            val_en = root / 'val.en'
            val_vi = root / 'val.vi'
            vocab_dir = root / 'vocab'

            train_en.write_text('hello one\nhello two\nhello three\nhello four\nhello five\n', encoding='utf-8')
            train_vi.write_text('chao mot\nchao hai\nchao ba\nchao bon\nchao nam\n', encoding='utf-8')
            val_en.write_text('hello one\nhello two\nhello three\n', encoding='utf-8')
            val_vi.write_text('chao mot\nchao hai\nchao ba\n', encoding='utf-8')

            dataset = NMTDataset('en', 'vi', str(vocab_dir), overwrite_vocab=True, min_freq=1)
            train_loader, val_loader = dataset.build_dataset(
                inp_path=str(train_en),
                targ_path=str(train_vi),
                batch_size=2,
                max_length=6,
                num_examples=4,
                val_inp_path=str(val_en),
                val_targ_path=str(val_vi),
                val_examples=2,
            )

            self.assertEqual(len(train_loader.dataset), 4)
            self.assertEqual(len(val_loader.dataset), 2)

    def test_load_parallel_lines_non_positive_num_examples(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = pathlib.Path(tmp_dir)
            en_path = root / 'train.en'
            vi_path = root / 'train.vi'
            en_path.write_text('one a\ntwo b\nthree c\nfour d\nfive e\n', encoding='utf-8')
            vi_path.write_text('mot a\nhai b\nba c\nbon d\nnam e\n', encoding='utf-8')

            dataset = NMTDataset('en', 'vi', str(root / 'vocab'), overwrite_vocab=True, min_freq=1)
            inp_neg, targ_neg = dataset.load_parallel_lines(str(en_path), str(vi_path), num_examples=-1)
            inp_zero, targ_zero = dataset.load_parallel_lines(str(en_path), str(vi_path), num_examples=0)
            inp_none, targ_none = dataset.load_parallel_lines(str(en_path), str(vi_path), num_examples=None)
            inp_pos, targ_pos = dataset.load_parallel_lines(str(en_path), str(vi_path), num_examples=2)

            self.assertEqual(len(inp_neg), 5)
            self.assertEqual(len(targ_neg), 5)
            self.assertEqual(len(inp_zero), 5)
            self.assertEqual(len(targ_zero), 5)
            self.assertEqual(len(inp_none), 5)
            self.assertEqual(len(targ_none), 5)
            self.assertEqual(len(inp_pos), 2)
            self.assertEqual(len(targ_pos), 2)


if __name__ == '__main__':
    unittest.main()
