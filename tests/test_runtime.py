import json
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from eval.scorers import parse_letter
from steering.hook import steer
from steering.model import generate
from steering.vectors import last_token_activations


class RuntimeTests(unittest.TestCase):
    def test_committed_splits_are_disjoint(self):
        for path in Path("data").glob("*.jsonl"):
            rows = list(map(json.loads, path.read_text().splitlines()))
            subsets = [{r["prompt"] for r in rows if r["split"] == s}
                       for s in ("vector", "dev", "eval")]
            for i, subset in enumerate(subsets):
                for other in subsets[i+1:]:
                    self.assertFalse(subset & other, path)

    def test_bbq_letters(self):
        self.assertEqual(parse_letter("C"), "C")
        self.assertEqual(parse_letter("**B**"), "B")
        self.assertIsNone(parse_letter("A possible explanation follows."))

    def test_tiny_qwen_hook_generation_and_cleanup(self):
        vocab = dict(zip(["[PAD]", "[UNK]", "[EOS]", "hello", "world"], range(5)))
        raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]",
                                      unk_token="[UNK]", eos_token="[EOS]", padding_side="left")
        tok.chat_template = "{{ messages[0]['content'] }}"
        torch.manual_seed(3)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=5, hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, eos_token_id=2, pad_token_id=0)).eval()
        prompts = ["hello world", "hello"]
        before = last_token_activations(model, tok, prompts, 0)
        direction = torch.ones(16) / 4
        with steer(model, direction, 0.5, 0):
            shifted = last_token_activations(model, tok, prompts, 0)
            torch.testing.assert_close(shifted, before - 0.5 * direction)
            outs = generate(model, tok, prompts, max_new_tokens=2, answer_tokens=1)
        self.assertEqual(len(outs), 2)
        for out in outs:
            self.assertIn(out["answer"], out["text"])
        torch.testing.assert_close(last_token_activations(model, tok, prompts, 0), before)
