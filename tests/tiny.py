"""Builds a tiny random Llama-style model pair and a BPE tokenizer with a ChatML template, saved to disk, so that the
full pipeline can be tested without downloading anything."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CHATML = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def build(outdir: str, vocab_size: int = 400, seed_base: int = 0, seed_post: int = 1, n_layers: int = 4,
          planted: bool = False, base_scale: float = 12.0, post_scale: float = 24.0, planted_layer: int = 10,
          planted_noise: float = 0.6):
    """planted=False: base and post are independent random models (unit tests).
    planted=True: post = copy of base with (i) the unembedding scaled by post_scale/base_scale (a pure readout
    temperature change, H1) and (ii) a random perturbation added to the MLP output of one middle layer (a localized
    component change, H3). The pipeline should then find a positive gap, a weight-dominated decomposition, partial
    temperature recovery, and a patching recovery curve that changes at the planted layer."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from p0 import data_lists as D
    from p0.prompts import FEWSHOT_HEADER

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = [FEWSHOT_HEADER] + list(D.US_STATES) + [e[0] for e in D.ELEMENTS] + [str(i) for i in range(0, 501)]
    corpus += ["Heads Tails A B C D E Reply with only the number name letter outcome. probability"]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    special = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<pad>"]
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus * 3, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<pad>",
                                  unk_token="<unk>", additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tok.chat_template = CHATML
    tok.save_pretrained(out / "tok")
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
                      tie_word_embeddings=False)
    if not planted:
        for name, seed in (("base", seed_base), ("post", seed_post)):
            torch.manual_seed(seed)
            m = LlamaForCausalLM(cfg)
            m.save_pretrained(out / name)
            tok.save_pretrained(out / name)
        return out
    torch.manual_seed(seed_base)
    base = LlamaForCausalLM(cfg)
    with torch.no_grad():
        base.lm_head.weight.mul_(base_scale)
    base.save_pretrained(out / "base")
    tok.save_pretrained(out / "base")
    torch.manual_seed(seed_post)
    post = LlamaForCausalLM(cfg)
    post.load_state_dict(base.state_dict())
    with torch.no_grad():
        post.lm_head.weight.mul_(post_scale / base_scale)
        W = post.model.layers[planted_layer].mlp.down_proj.weight
        W.add_(planted_noise * W.std() * torch.randn_like(W) * 10)
    post.save_pretrained(out / "post")
    tok.save_pretrained(out / "post")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default="/tmp/p0_tiny")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--n_layers", type=int, default=4)
    a = ap.parse_args()
    build(a.outdir, planted=a.planted, n_layers=a.n_layers)
