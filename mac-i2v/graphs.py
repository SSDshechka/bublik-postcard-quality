"""Specialize the native LTX-2.5 Metal graphs for a numbered scene and window."""
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/"settings.json").read_text("utf8"))
DIT="ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf"
VAE="ltx-2.5-video-vae-conv-bf16.safetensors"
TEXT="gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf"


def quote(path):
    return json.dumps(str(path).replace("\\","/"),ensure_ascii=False)


def encode_graph(description,models,encoder,backend="cpu"):
    return f'''fn main() {{
    text = load_text_encoder({quote(encoder)}, family="ltxav", backend={quote(backend)}, params_backend="cpu", projection_path={quote(models/DIT)})
    ctx = encode_prompt(text, {quote(description)}, width=576, height=1024)
    tensor::save("context.npy",ctx.crossattn)
    tensor::save("context_audio.npy",ctx.extra_crossattn[0])
    return {{context=ctx.crossattn}}
}}
'''


def sampler(models,seed,window,added,k):
    history=3 if window else 1
    count=(history+added-1)*8+1
    text=(ROOT/"sample.dgl").read_text("utf8")
    text=text.replace('"models/'+DIT+'"',quote(models/DIT)).replace('"models/'+VAE+'"',quote(models/VAE))
    text=text.replace("width = 352","width = 576").replace("height = 640","height = 1024")
    text=text.replace("frames = 153",f"frames = {count}").replace("seed = 619607",f"seed = {seed+window}")
    text=text.replace("shape[1],19,shape[3]",f"shape[1],{added},shape[3]")
    if window:
        text=text.replace("    future =", '    history = tensor::load("history.npy")\n    future =')
        text=text.replace("[first,future],axis=2","[history,future],axis=2")
        text=text.replace("vmask = tensor::concat([tensor::zeros(tensor::shape(first))",
                          "vmask = tensor::concat([tensor::zeros(tensor::shape(history))")
    text=text.replace("sigmas[0:5]",f"sigmas[{2*k}:{2*k+3}]")
    if k:
        text=re.sub(r"^    start = add_noise.*$",f'    start = tensor::load("s{k}.npy")',text,flags=re.M)
    if k==3:
        text=text.replace("finish=false","finish=true")
        text=text[:text.index('    tensor::save("step4.npy"')]+'''    motion = sampled[:, :, :shape[2], :shape[3]]
    tensor::save("performance.npy",motion)
    return {latent=motion}
}
'''
    else:
        text=text.replace('"step4.npy"',f'"s{k+1}.npy"')
    return text


def decoder(models):
    return (ROOT/"decode.dgl").read_text("utf8").replace('"models/'+VAE+'"',quote(models/VAE))
