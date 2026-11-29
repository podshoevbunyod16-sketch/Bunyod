"""Offline worker for local safetensors causal language models; no remote code."""
from __future__ import annotations
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path


def main(config_path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    source = cfg['model_path']
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    model.to('cpu')
    model.train()
    before = hashlib.sha256(model.get_input_embeddings().weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    splits = json.loads(Path(cfg['splits_path']).read_text(encoding='utf-8'))
    if not splits.get('train') or not splits.get('val'):
        raise ValueError('Separate nonempty train and validation splits are required')
    def tokens(text):
        result = tok(text, return_tensors='pt', truncation=True, max_length=cfg['context_length'])
        return result if result['input_ids'].shape[1] >= 2 else None
    started = time.monotonic()
    losses = []
    for _ in range(cfg['epochs']):
        for text in splits['train']:
            inputs = tokens(text)
            if inputs is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=inputs['input_ids']).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss, stopping without saving a checkpoint')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Non-finite gradients, stopping without saving a checkpoint')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
    if not losses:
        raise ValueError('No training record had at least two tokens')
    model.eval()
    val_losses = []
    with torch.no_grad():
        for text in splits['val']:
            inputs = tokens(text)
            if inputs is not None:
                loss = model(**inputs, labels=inputs['input_ids']).loss
                if torch.isfinite(loss):
                    val_losses.append(float(loss))
    if not val_losses:
        raise ValueError('No usable validation records; stopping without checkpoint')
    after = hashlib.sha256(model.get_input_embeddings().weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if before == after:
        raise ValueError('Input embedding weights did not change; stopping without checkpoint')
    output = Path(cfg['output_path'])
    output.mkdir()
    model.save_pretrained(output, safe_serialization=True)
    tok.save_pretrained(output)
    result = {'status':'completed', 'steps':len(losses), 'training_loss_last':losses[-1],
              'validation_loss':sum(val_losses)/len(val_losses), 'weights_changed':before != after,
              'initial_embedding_sha256':before, 'final_embedding_sha256':after,
              'elapsed_seconds':time.monotonic()-started, 'torch':torch.__version__,
              'transformers':transformers.__version__, 'python':sys.version.split()[0],
              'platform':platform.platform(), 'device':'cpu', 'trust_remote_code':False,
              'dataset_sha256':cfg['dataset_sha256'], 'split_sha256':cfg['split_sha256'],
              'model_sha256':cfg['model_sha256'], 'seed':cfg['seed'], 'configuration':{
                  k:cfg[k] for k in ('epochs','learning_rate','context_length','seed')},
              'code_version':cfg['code_version'], 'source_hashes':cfg['source_hashes'],
              'model_config_sha256':cfg['model_config_sha256'], 'tokenizer_sha256':cfg['tokenizer_sha256'], 'model_path':source}
    (Path(cfg['run_path']) / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

if __name__ == '__main__':
    main(sys.argv[1])
