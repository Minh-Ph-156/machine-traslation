import contextlib
import importlib
import io
import math
import pathlib
import tempfile
import time
import unittest
import torch
import predict
from data import NMTDataset
from transformer.model import Transformer
from transformer.optimizer import CustomLearningRateScheduler
from trainer import Trainer
from predict import post_process_translation, split_into_sentences, translate_text


class PipelineIntegrationTest(unittest.TestCase):
    def _build_tiny_pipeline(self, root_dir):
        root = pathlib.Path(root_dir)
        train_en = root / 'train.en'
        train_vi = root / 'train.vi'
        vocab_dir = root / 'vocab'
        ckpt_dir = root / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        en_lines = [
            'hello world .',
            'i love you .',
            'good morning .',
            'hello world .',
            'i love you .',
            'good morning .',
        ]
        vi_lines = [
            'xin chao the gioi .',
            'toi yeu ban .',
            'chao buoi sang .',
            'xin chao the gioi .',
            'toi yeu ban .',
            'chao buoi sang .',
        ]
        train_en.write_text('\n'.join(en_lines) + '\n', encoding='utf-8')
        train_vi.write_text('\n'.join(vi_lines) + '\n', encoding='utf-8')

        dataset = NMTDataset('en', 'vi', str(vocab_dir), overwrite_vocab=True, min_freq=1)
        train_loader, val_loader = dataset.build_dataset(
            inp_path=str(train_en),
            targ_path=str(train_vi),
            batch_size=2,
            max_length=10,
        )

        model = Transformer(
            n=1,
            h=2,
            inp_vocab_size=len(dataset.inp_tokenizer.word2idx),
            targ_vocab_size=len(dataset.targ_tokenizer.word2idx),
            d_model=16,
            d_ff=32,
            activation='gelu',
            dropout_rate=0.0,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0)
        scheduler = CustomLearningRateScheduler(optimizer, d_model=16, warmup_steps=4)
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            epochs=1,
            checkpoint_folder=str(ckpt_dir),
            scheduler=scheduler,
            tensorboard=False,
            targ_tokenizer=dataset.targ_tokenizer,
            max_length=10,
        )
        return dataset, train_loader, val_loader, model, trainer, ckpt_dir

    def test_trainer_steps_bleu_and_checkpoints(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            _, train_loader, val_loader, model, trainer, ckpt_dir = self._build_tiny_pipeline(tmp_dir)

            inp, tar = next(iter(train_loader))
            loss_val, acc_val = trainer.train_step(inp, tar)
            self.assertTrue(math.isfinite(loss_val))
            self.assertGreaterEqual(acc_val, 0.0)
            self.assertLessEqual(acc_val, 1.0)

            val_loss, val_acc = trainer.evaluate(val_loader)
            self.assertTrue(math.isfinite(val_loss))
            self.assertGreaterEqual(val_acc, 0.0)
            self.assertLessEqual(val_acc, 1.0)

            bleu = trainer.calculate_bleu(val_loader)
            self.assertIsInstance(bleu, float)
            self.assertGreaterEqual(bleu, 0.0)
            self.assertLessEqual(bleu, 100.0)

            ckpt_1 = str(ckpt_dir / 'ckpt_1.pt')
            ckpt_2 = str(ckpt_dir / 'ckpt_2.pt')
            trainer.save_checkpoint(ckpt_1)
            time.sleep(0.02)
            trainer.save_checkpoint(ckpt_2)

            latest = trainer.get_latest_checkpoint()
            self.assertEqual(pathlib.Path(latest), pathlib.Path(ckpt_2))

            saved_weight = model.ffn.weight.detach().clone()
            with torch.no_grad():
                model.ffn.weight.zero_()
            trainer.load_checkpoint(latest)
            self.assertTrue(torch.equal(model.ffn.weight, saved_weight))

    def test_predict_utilities_and_translate_text(self):
        self.assertEqual(
            post_process_translation('xin chao , the gioi ! ban khoe khong ?'),
            'Xin chao, the gioi! Ban khoe khong?'
        )
        self.assertEqual(
            post_process_translation('( xin chao )'),
            '(xin chao)'
        )
        self.assertEqual(
            split_into_sentences('Hello world. How are you? Great!'),
            ['Hello world.', 'How are you?', 'Great!']
        )

        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset, _, _, model, trainer, _ = self._build_tiny_pipeline(tmp_dir)

            greedy_out = translate_text(
                'Hello world. I love you.',
                model,
                dataset,
                max_length=10,
                beam_size=1,
                device=trainer.device,
            )
            beam_out = translate_text(
                'Hello world. I love you.',
                model,
                dataset,
                max_length=10,
                beam_size=2,
                device=trainer.device,
            )
            self.assertIsInstance(greedy_out, str)
            self.assertIsInstance(beam_out, str)
            self.assertFalse(model.training)

    def test_import_predict_under_redirected_stdout(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            reloaded = importlib.reload(predict)
        self.assertTrue(hasattr(reloaded, 'translate_text'))

    def test_trainer_fit_empty_loader_no_zero_division(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            _, _, _, _, trainer, _ = self._build_tiny_pipeline(tmp_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                trainer.fit([], None)


if __name__ == '__main__':
    unittest.main()
