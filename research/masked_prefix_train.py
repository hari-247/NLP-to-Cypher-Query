"""Train the identical masked loss without projecting always-masked prefix positions."""
import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as original_load
from mlx_lm.utils import dequantize_model
from mlx_lm.tuner.trainer import default_loss,iterate_batches
import mlx_lm.lora as lora

orig_train=lora.train

def load(*args, **kwargs):
    model,tok=original_load(*args, **kwargs)
    model=dequantize_model(model)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model,tok

def train(*a,**kw):
    assert not a
    model=kw['model']
    training=kw['train_dataset']
    validation=kw['val_dataset']
    offsets=[]
    longest=0
    for ds in (training,validation):
        for i in range(len(ds)):
            keys,offset=ds[i]
            offsets.append(offset)
            longest=max(longest,len(keys))
    assert longest<=kw['args'].max_seq_length and min(offsets)>1
    prefix=min(offsets)-1
    def loss(m,batch,lengths):
        hidden=m.model(batch[:,:-1])[:,prefix:,:]
        logits=m.model.embed_tokens.as_linear(hidden) if m.args.tie_word_embeddings else m.lm_head(hidden)
        targets=batch[:,prefix+1:]
        steps=mx.arange(prefix+1,batch.shape[1])
        mask=mx.logical_and(steps>=lengths[:,0:1],steps<=lengths[:,1:])
        ntoks=mask.sum()
        ce=(nn.losses.cross_entropy(logits,targets)*mask).astype(mx.float32).sum()/ntoks
        return ce,ntoks
    ids,offset=training[0]
    b,le=mx.array([ids]),mx.array([[offset,len(ids)]])
    ref,nt0=default_loss(model,b,le)
    new,nt1=loss(model,b,le)
    mx.eval(ref,nt0,new,nt1)
    diff=abs(ref.item()-new.item())
    assert diff<1e-5 and nt0.item()==nt1.item(),(ref.item(),new.item())
    proof=dict(prefix_projection_positions_skipped=prefix,largest_sequence=longest,
               reference_loss=ref.item(),optimized_loss=new.item(),same_token_count=nt0.item())
    print('Masked-loss parity:',proof,flush=True)
    Path('runs/masked-loss-parity.json').write_text(json.dumps(proof,indent=2)+'\n')
    kw['loss']=loss
    return orig_train(**kw)

lora.load=load
lora.train=train
lora.main()
