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
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    backend = cfg.get('backend', 'peft')
    if backend == 'unsloth':
        import unsloth
        from unsloth import FastLanguageModel
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    source = cfg['model_path']
    if backend == 'unsloth':
        model, tok = FastLanguageModel.from_pretrained(model_name=source, max_seq_length=cfg['context_length'],
            dtype=torch.float32, load_in_4bit=False, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, use_gradient_checkpointing=False)
    else:
        tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    method = cfg.get('method', 'full')
    peft_version = None
    accelerate_version = None
    if method == 'lora':
        import peft
        import accelerate
        from peft import LoraConfig, TaskType, get_peft_model
        targets = {'gpt2': ['c_attn'], 'llama': ['q_proj', 'v_proj'], 'qwen2': ['q_proj', 'v_proj']}
        if model.config.model_type not in targets:
            raise ValueError('LoRA supports GPT-2, Llama and Qwen2 architectures only')
        if backend == 'unsloth':
            model = FastLanguageModel.get_peft_model(model, r=cfg['lora_rank'], lora_alpha=cfg['lora_rank'] * 2,
                lora_dropout=0.0, target_modules=targets[model.config.model_type], bias='none',
                random_state=cfg['seed'], use_gradient_checkpointing=False)
        else:
            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.CAUSAL_LM, r=cfg['lora_rank'], lora_alpha=cfg['lora_rank'] * 2,
                lora_dropout=0.0, target_modules=targets[model.config.model_type], bias='none'))
        peft_version = peft.__version__
        accelerate_version = accelerate.__version__
    elif method != 'full':
        raise ValueError('Unsupported training method')
    model.to('cpu')
    model.train()
    def trainable_hash():
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                digest.update(name.encode('utf-8'))
                digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    before = trainable_hash() if method == 'lora' else hashlib.sha256(model.get_input_embeddings().weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    if not trainable_count:
        raise ValueError('No trainable parameters')
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg['learning_rate'])
    splits = json.loads(Path(cfg['splits_path']).read_text(encoding='utf-8'))
    if not splits.get('train') or not splits.get('val'):
        raise ValueError('Separate nonempty train and validation splits are required')
    limits = [cfg['context_length']]
    for attr in ('max_position_embeddings', 'n_positions'):
        value = getattr(model.config, attr, None)
        if isinstance(value, int) and value >= 2:
            limits.append(value)
    effective_context = min(limits)
    def token_windows(text):
        ids = tok(text, truncation=False, return_attention_mask=False, return_token_type_ids=False)['input_ids']
        if len(ids) < 2:
            return
        for start in range(0, len(ids), effective_context):
            chunk = ids[start:start + effective_context]
            if len(chunk) == 1:
                chunk = ids[start - 1:start + 1]
            input_ids = torch.tensor([chunk], dtype=torch.long)
            yield {'input_ids': input_ids, 'attention_mask': torch.ones_like(input_ids)}
    started = time.monotonic()
    losses = []
    for _ in range(cfg['epochs']):
        for text in splits['train']:
            for inputs in token_windows(text):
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
            for inputs in token_windows(text):
                loss = model(**inputs, labels=inputs['input_ids']).loss
                if torch.isfinite(loss):
                    val_losses.append(float(loss))
    if not val_losses:
        raise ValueError('No usable validation records; stopping without checkpoint')
    after = trainable_hash() if method == 'lora' else hashlib.sha256(model.get_input_embeddings().weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if before == after:
        raise ValueError('Tracked trainable weights did not change; stopping without checkpoint')
    output = Path(cfg['output_path'])
    output.mkdir()
    model.save_pretrained(output, safe_serialization=True)
    tok.save_pretrained(output)
    result = {'status':'completed', 'steps':len(losses), 'training_loss_last':losses[-1],
              'validation_loss':sum(val_losses)/len(val_losses), 'validation_windows':len(val_losses),
              'effective_context_length':effective_context, 'windowing':'disjoint token windows; one preceding token for final singleton', 'weights_changed':before != after,
              'initial_embedding_sha256':before if method == 'full' else None, 'final_embedding_sha256':after if method == 'full' else None,
              'backend':backend, 'unsloth_version':unsloth.__version__ if backend == 'unsloth' else None,
              'method':method, 'model_type': model.config.model_type, 'tracked_weights_sha256_before':before, 'tracked_weights_sha256_after':after,
              'tracked_weights_scope':'all trainable adapter tensors' if method == 'lora' else 'input embeddings',
              'trainable_parameters':trainable_count, 'total_parameters':total_count, 'peft':peft_version, 'accelerate':accelerate_version,
              'elapsed_seconds':time.monotonic()-started, 'torch':torch.__version__,
              'transformers':transformers.__version__, 'python':sys.version.split()[0],
              'platform':platform.platform(), 'device':'cpu', 'trust_remote_code':False,
              'dataset_sha256':cfg['dataset_sha256'], 'split_sha256':cfg['split_sha256'],
              'model_sha256':cfg['model_sha256'], 'model_files_sha256':cfg.get('model_files_sha256'),
              'weight_index_sha256':cfg.get('weight_index_sha256'), 'seed':cfg['seed'], 'configuration':{
                  k:cfg[k] for k in ('epochs','learning_rate','context_length','seed')},
              'code_version':cfg['code_version'], 'source_hashes':cfg['source_hashes'], 'lora_rank':cfg['lora_rank'] if method == 'lora' else None,
              'model_config_sha256':cfg['model_config_sha256'], 'tokenizer_sha256':cfg['tokenizer_sha256'], 'model_path':source}
    (Path(cfg['run_path']) / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

if __name__ == '__main__':
    main(sys.argv[1])
