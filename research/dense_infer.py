"""Reproduce native MLX adapter inference with 4-bit weights expanded in RAM."""
import mlx.core as mx
import mlx_lm
from mlx_lm.utils import dequantize_model
import runpy
orig=mlx_lm.load
def load(*args,**kwargs):
    model,tok=orig(*args,**kwargs)
    model=dequantize_model(model)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model,tok
mlx_lm.load=load
runpy.run_path('cypher_lab.py',run_name='__main__')
