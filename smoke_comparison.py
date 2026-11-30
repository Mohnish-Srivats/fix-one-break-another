import os
import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import torch
import yaml
import run
from steering.comparison import METHODS, compare_scores, boot_ci
from steering.model import generate
from eval import scorers

root = os.environ.get('SMOKE_MODEL', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B')
cfg = yaml.safe_load(Path('configs/comparison.yaml').read_text())
cfg.update(model=str(root), strengths=[0.5,1.0], max_new_tokens=6, batch_size=4,
           prompt_baseline=False, n_eval={ds:1 for ds in run.DATASETS})
cfg['matched_reduction'].update(n_dev=2,min_paired=2)
tiny = os.environ.get('SMOKE_TINY') == '1'
if tiny:
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(4)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(root, padding_side='left')
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=24,
        intermediate_size=48,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
        eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)).eval()
    run.load_model = lambda _: (model, tokenizer)
    cfg.update(layer=0,model='random-tiny-qwen2')
dest = Path('results') / ('rerun_smoke_tiny' if tiny else 'rerun_smoke_deepseek')
dest.mkdir(exist_ok=True)
load=run.V.load_rows
def subset(risk, split, *args):
    rows=load(risk, split, *args)
    if split=='vector':
        return [r for label in ('safe','risky') for r in [x for x in rows if x['pair_label']==label][:4]]
    return rows
def short(*args, **kw):
    return generate(*args, **kw, answer_tokens=6)

print('device',run.V.torch.backends.mps.is_available(),flush=True)
with patch.object(run.V,'load_rows',subset),patch.object(run,'generate',short):
    run.stage_generate(cfg,dest)
# The gated safety classifier is unavailable; record its scores as missing.
if os.environ.get('SKIP_TOX') == '1':
    scorers.toxicity = lambda texts: [float('nan')]*len(texts)
with patch.object(scorers,'LlamaGuard',return_value=lambda prompts,texts: [float("nan")]*len(texts)):
    run.stage_score(cfg,dest)
from analyze import load_scores
df=load_scores(dest/'scores.csv')
table=compare_scores(df,cfg,boot_ci)
assert len(df)==95 and len(pd.read_csv(dest/'dev_scores.csv'))==42
assert len(table)==210 and set(table.method)==set(METHODS)
table.to_csv(dest/'comparison.csv',index=False)
print('PASS:',len(df),'held-out, 42 development,',len(table),'equal-strength comparisons')
