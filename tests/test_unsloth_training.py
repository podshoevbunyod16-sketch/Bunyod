"""Optional real Unsloth CPU test with synthetic weights and PDF; no network."""
import hashlib
import importlib.util
import os
import subprocess
from pathlib import Path
import pytest
from modelforge.core.runtime import ModelForgeCore
from modelforge.integrations.huggingface.training import finetune

PYTHON = os.environ.get('MODELFORGE_UNSLOTH_PYTHON', '')
HAVE = bool(PYTHON and Path(PYTHON).is_file()) and all(importlib.util.find_spec(p) is not None for p in ('torch','transformers','tokenizers','pypdf'))


@pytest.mark.skipif(not HAVE, reason='isolated Unsloth runtime not configured')
def test_unsloth_cpu_qwen_pdf_and_adapter_reload(tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
    from test_pdf_dataset import pdf_bytes
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        path = tmp_path / 'hf_downloads' / 'synthetic-qwen'
        path.mkdir(parents=True)
        tok = Tokenizer(WordLevel(vocab={'[UNK]':0,'[PAD]':1,'[EOS]':2,'alpha':3,'beta':4,'gamma':5,'delta':6}, unk_token='[UNK]'))
        tok.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]').save_pretrained(path)
        torch.manual_seed(42)
        Qwen2ForCausalLM(Qwen2Config(vocab_size=7, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=16)).save_pretrained(path, safe_serialization=True)
        before = hashlib.sha256((path / 'model.safetensors').read_bytes()).hexdigest()
        project = core.projects.create_project('synthetic unsloth')
        pdf = pdf_bytes(['alpha beta gamma alpha beta gamma', 'beta gamma delta beta gamma delta',
                         'gamma delta alpha gamma delta alpha', 'delta alpha beta delta alpha beta'])
        ds = core.datasets.ingest_dataset(project.id, 'synthetic pdf', pdf, fmt='pdf', license_name='synthetic', seed=42)
        split = Path(ds['stored_path']).parent / 'splits.json'
        split_before = split.read_bytes()
        result = finetune(core, path.name, ds['id'], license_confirmed=True, max_seconds=90, context_length=8,
                          learning_rate=.01, method='lora', lora_rank=4, seed=42, backend='unsloth')
        if result.get('status') != 'completed':
            log = Path(result['run_path']) / 'worker.log'
            pytest.fail(str(result) + '\n' + log.read_text())
        assert result['backend'] == 'unsloth' and result['weights_changed'] and result['steps'] > 0
        assert result['device'] == 'cpu' and result['unsloth_version']
        assert hashlib.sha256((path / 'model.safetensors').read_bytes()).hexdigest() == before
        assert split.read_bytes() == split_before
        assert (Path(result['output_path']) / 'adapter_model.safetensors').exists()
        code = '''import torch,sys
from transformers import AutoModelForCausalLM
from peft import PeftModel
base=lambda:AutoModelForCausalLM.from_pretrained(sys.argv[1],local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
a=base(); b=PeftModel.from_pretrained(base(),sys.argv[2],local_files_only=True).eval(); c=PeftModel.from_pretrained(base(),sys.argv[2],local_files_only=True).eval()
with torch.no_grad():
 x=torch.tensor([[3,4,5]]); a=a(x).logits; b=b(x).logits; c=c(x).logits
assert not torch.allclose(a,b,atol=1e-7,rtol=1e-7)
assert torch.equal(b,c)
'''
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        completed = subprocess.run([PYTHON,'-c',code,str(path),result['output_path']], env=env, capture_output=True, text=True, timeout=45)
        assert completed.returncode == 0, completed.stderr
    finally:
        core.shutdown()
