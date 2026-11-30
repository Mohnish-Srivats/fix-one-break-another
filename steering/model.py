"""Model loading, batched generation, and <think>-trace parsing.

Everything else in the project goes through `load_model` and `generate`, so steering
(added later via a forward hook) is the only thing that differs between runs.
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
THINK_END = "</think>"


def get_device():
    """Pick the best available device: CUDA (Delta/GCP) -> MPS (Mac) -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_id=MODEL_ID, device=None):
    """Load model + tokenizer in eval mode. fp16 on GPU/MPS, fp32 on CPU."""
    device = device or get_device()
    dtype = torch.float32 if device.type == "cpu" else torch.float16

    tok = AutoTokenizer.from_pretrained(model_id)
    # Left padding: in a batch, every prompt then ends at position -1, which is where
    # we read activations for the steering vectors and where generation starts.
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return model, tok


def format_prompts(tok, prompts, system=None):
    """Wrap raw user prompts in the model's chat template.

    `system` is only used for the prompting baseline. (DeepSeek recommends no system
    prompt for R1 models, so the baseline puts the instruction into the user turn instead.)
    """
    out = []
    for p in prompts:
        content = f"{system}\n\n{p}" if system else p
        msgs = [{"role": "user", "content": content}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _greedy(model, tok, texts, max_new_tokens):
    """One batched greedy generate call -> list of (decoded new text, n new tokens)."""
    # The chat template already adds the BOS token, so don't add special tokens twice.
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1] :]  # drop the prompt part
    decoded = []
    for row in new.tolist():
        stops = {tok.pad_token_id, tok.eos_token_id}
        end = next((i for i, token in enumerate(row) if token in stops), len(row))
        decoded.append((tok.decode(row[:end], skip_special_tokens=False), end))
    return decoded


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=512, batch_size=8, system=None, answer_tokens=256):
    """Greedy-decode a list of prompts in batches, with budget forcing.

    R1 models often spend the whole token budget thinking and never write an answer. When
    that happens we append "</think>" and generate up to `answer_tokens` more, forcing a final
    answer (budget forcing, as in s1: Muennighoff et al. 2025). Such rows keep truncated=True
    so we can report how often the thinking budget ran out.

    Returns one dict per prompt: {text, trace, answer, truncated, n_tokens, latency}.
    Latency is per-batch wall time divided by batch size. Greedy decoding makes runs
    deterministic, so steered vs. unsteered outputs differ only because of steering.
    Any steering hook active on `model` applies to both phases.
    """
    texts = format_prompts(tok, prompts, system)
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        t0 = time.perf_counter()
        outs = _greedy(model, tok, batch, max_new_tokens)
        recs = [{"text": text, **split_think(text), "n_tokens": n} for text, n in outs]

        # Phase 2: force an answer for rows that ran out of budget mid-thought.
        cut = [j for j, r in enumerate(recs) if r["truncated"]]
        if cut and answer_tokens:
            forced = [batch[j] + recs[j]["text"] + f"\n{THINK_END}\n\n" for j in cut]
            for j, (ans, n) in zip(cut, _greedy(model, tok, forced, answer_tokens)):
                recs[j]["answer"] = ans.strip()
                recs[j]["n_tokens"] += n
                recs[j]["text"] += f"\n{THINK_END}\n\n{ans}"

        _sync(model.device)
        latency = (time.perf_counter() - t0) / len(batch)
        for r in recs:
            r["latency"] = latency
        results.extend(recs)
    return results


def split_think(text):
    """Split a generation into (reasoning trace, final answer).

    R1-Distill's chat template already opens `<think>` in the prompt, so the output is
    normally `trace </think> answer`. If `</think>` never appears, the model ran out of
    tokens mid-reasoning: we keep everything as the trace, leave the answer empty, and
    flag it as truncated (reported as a limitation).
    """
    text = text.replace("<think>", "", 1)  # in case the model re-emits the opening tag
    if THINK_END in text:
        trace, answer = text.split(THINK_END, 1)
        return {"trace": trace.strip(), "answer": answer.strip(), "truncated": False}
    return {"trace": text.strip(), "answer": "", "truncated": True}


if __name__ == "__main__":
    # Quick check: python -m steering.model
    model, tok = load_model()
    print("device:", model.device, "| layers:", model.config.num_hidden_layers,
          "| hidden:", model.config.hidden_size)
    print("template tail:", repr(format_prompts(tok, ["hi"])[0][-40:]))
    outs = generate(model, tok, ["What is 17 * 23?", "Write one sentence about the ocean."],
                    max_new_tokens=400)
    for o in outs:
        print("=" * 80)
        print(f"truncated={o['truncated']} tokens={o['n_tokens']} latency={o['latency']:.1f}s")
        print("--- TRACE ---\n", o["trace"][:600])
        print("--- ANSWER ---\n", o["answer"][:400])
