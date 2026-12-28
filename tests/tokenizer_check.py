"""Optional native prompt oracle. Supply fd3-prompt, GGUF, and the HF tokenizer.json."""
import subprocess
import sys

from tokenizers import Tokenizer


def main(binary, model, tokenizer):
    ref = Tokenizer.from_file(tokenizer)
    cases = ["早上好，今天想去哪儿？", "Hello world!", "　<|speaker:15|> 你好",
             "[laughs] abc あい🚀", *[f"<|speaker:{i}|> 你好" for i in range(16)]]
    bad = [" ", "<|speaker:00|>", "<|speaker:16|>", "a<|voice|>", "<|im_end|>",
           "<|semantic:1|>", "bad<|speaker"]
    raw = ("\n".join(cases + bad) + "\n").encode()
    rows = subprocess.check_output([binary, model], input=raw).decode().splitlines()
    for row, text in zip(rows, cases):
        body = text if text.lstrip().startswith("<|speaker:") else "<|speaker:0|> " + text
        parts = ["<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n",
                 "<|im_start|>user\n", body, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"]
        if [i for part in parts for i in ref.encode(part).ids] != list(map(int, row.split())):
            raise RuntimeError(f"prompt mismatch for {text!r}")
    if rows[len(cases):] != ["invalid"] * len(bad):
        raise RuntimeError("invalid text accepted")


if __name__ == "__main__":
    main(*sys.argv[1:])
