"""Check the tokenizer contract with a tiny in-memory vocabulary."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speak import check_tokenizer
from tokenizers import Tokenizer, models


vocab = {"<|im_start|>": 248045, "<|im_end|>": 248046, "<|voice|>": 248081,
         "<|speaker:0|>": 248083, "<|semantic:0|>": 248099, "<|semantic:4095|>": 252194}
check_tokenizer(Tokenizer(models.WordLevel(vocab)))
for key in vocab:
    try:
        check_tokenizer(Tokenizer(models.WordLevel({**vocab, key: 0})))
    except ValueError:
        continue
    raise RuntimeError(f"accepted incompatible tokenizer at {key}")
