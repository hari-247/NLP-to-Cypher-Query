import json,re,sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from gguf import GGUFWriter
p=Path(sys.argv[1]); cfg=json.loads((p/'adapter_config.json').read_text())['lora_parameters']
w=GGUFWriter(sys.argv[2],'qwen3')
w.add_type('adapter');w.add_string('adapter.type','lora');w.add_float32('adapter.lora.alpha',cfg['rank']*cfg['scale'])
names=dict(down_proj='ffn_down',gate_proj='ffn_gate',up_proj='ffn_up',k_proj='attn_k',q_proj='attn_q',v_proj='attn_v',o_proj='attn_output')
for name,t in sorted(mx.load(str(p/'adapters.safetensors')).items()):
    i,n,a=re.fullmatch(r'model.layers\.(\d+)\.(?:mlp|self_attn)\.([a-z_]+)\.lora_([ab])',name).groups()
    w.add_tensor(f'blk.{i}.{names[n]}.weight.lora_{a}',np.ascontiguousarray(np.array(t.astype(mx.float32)).T))
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
