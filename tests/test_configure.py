from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from configure import prepare_tokenizer


class TokenizerPreservationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "tokenizer112"
        self.directory.mkdir()
        self.processor = Mock()
        self.processor.get_piece_size.return_value = 112
        self.spm = SimpleNamespace(
            SentencePieceTrainer=Mock(),
            SentencePieceProcessor=Mock(return_value=self.processor),
        )
        self.modules = patch.dict("sys.modules", {"sentencepiece": self.spm})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_configs_only_preserves_all_tokenizer_files_even_with_overwrite(self):
        originals = {
            "tokenizer.model": b"existing model bytes",
            "tokenizer.vocab": b"existing vocabulary",
            "vocab.txt": b"existing nemo vocabulary",
        }
        for name, contents in originals.items():
            (self.directory / name).write_bytes(contents)

        result = prepare_tokenizer(self.root, configs_only=True, overwrite=True)

        self.assertIs(result, self.processor)
        self.spm.SentencePieceTrainer.train.assert_not_called()
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.directory.iterdir()}, originals
        )

    def test_configs_only_never_trains_a_missing_tokenizer(self):
        with self.assertRaisesRegex(FileNotFoundError, "configs-only requires"):
            prepare_tokenizer(self.root, configs_only=True, overwrite=True)
        self.spm.SentencePieceTrainer.train.assert_not_called()
        self.spm.SentencePieceProcessor.assert_not_called()

    def test_configs_only_rejects_incompatible_tokenizer_without_mutation(self):
        model = self.directory / "tokenizer.model"
        model.write_bytes(b"incompatible model")
        self.processor.get_piece_size.return_value = 111
        with self.assertRaisesRegex(ValueError, "Expected 112"):
            prepare_tokenizer(self.root, configs_only=True, overwrite=True)
        self.assertEqual(model.read_bytes(), b"incompatible model")
        self.spm.SentencePieceTrainer.train.assert_not_called()

    def test_default_mode_refuses_to_replace_existing_tokenizer(self):
        model = self.directory / "tokenizer.model"
        model.write_bytes(b"existing model")
        with self.assertRaises(FileExistsError):
            prepare_tokenizer(self.root)
        self.spm.SentencePieceTrainer.train.assert_not_called()
        self.assertEqual(model.read_bytes(), b"existing model")


if __name__ == "__main__":
    unittest.main()
