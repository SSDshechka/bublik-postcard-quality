"""Generate a silent postcard from its original full-scene reference on Apple Silicon."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps

from export import export
from graphs import CONFIG, DIT, ROOT, TEXT, VAE, decoder, encode_graph, sampler
from stages import save, sha, stage


def context_check(*files):
    for file in files:
        x=np.load(file,mmap_mode="r")
        if not np.isfinite(x).all() or x.std()<.0001:
            raise ValueError(f"Empty prompt embedding {file}")


def run(args,dest,card,models,cli,encoder):
    lengths=CONFIG["new_states"][args.length]
    ref=ROOT/card["image"]
    if sha(ref)!=card["sha256"]:
        raise ValueError("Source reference checksum differs")
    beats=json.loads((ROOT/"beats.json").read_text("utf8"))[args.scene]
    silent=np.load(ROOT/"silence.npy")
    fit=ImageOps.fit(Image.open(ref).convert("RGB"),(576,1024),method=Image.Resampling.LANCZOS)
    pieces=[]
    for i,add in enumerate(lengths):
        folder=dest/f"take-{i:02}"
        folder.mkdir(parents=True,exist_ok=True)
        hist=3 if i else 1
        frames=(add+hist-1)*8+1
        phase=min(3,4*i//len(lengths))
        desc=" ".join([CONFIG["common"],card["scene"],beats[phase]])
        cache=dest/f"prompt-{phase}"
        stage(cache,"encode",encode_graph(desc,models,encoder,args.encoder_device),["context.npy","context_audio.npy"],
              context_check,cli,args.check,cpu=args.encoder_device=="cpu",encoder=True)
        if not args.check:
            fit.save(folder/"pose0.png")
            for name in ["context.npy","context_audio.npy"]:
                link=folder/name
                if not link.exists():
                    link.symlink_to((cache/name).resolve())
            np.save(folder/"audio.npy",silent[:,:,:((round(frames/30*100)+4)//4)])
            if i:
                np.save(folder/"history.npy",pieces[-1][:,:,-3:])
        for k in range(4):
            def validate(path):
                x=np.load(path,mmap_mode="r")
                if x.ndim!=5 or x.shape[2:]!=(hist+add+(k!=3),32,18) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid checkpoint {x.shape}")
                if k==3 and (x.shape[1]!=128 or (i and not np.allclose(x[:,:,:3],pieces[-1][:,:,-3:],atol=.001,rtol=0))):
                    raise ValueError("Motion history differs")
            file="performance.npy" if k==3 else f"s{k+1}.npy"
            stage(folder,f"step{k}",sampler(models,card["seed"],i,add,k),[file],validate,cli,args.check)
        if not args.check:
            pieces.append(np.load(folder/"performance.npy"))
    if args.check:
        stage(dest/"decode","decode",decoder(models),[],lambda:None,cli,True)
    else:
        export(dest,pieces,81 if args.length=="pilot" else 30*int(args.length),models,cli)
        print(dest/"master.mp4")


if __name__=="__main__":
    cards=json.loads((ROOT/"cards.json").read_text("utf8"))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",choices=cards)
    parser.add_argument("--length",choices=CONFIG["new_states"],default="pilot")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--encoder-device",choices=["metal","cpu"],default="metal",
                        help="Compute device for Gemma (default: metal on Apple Silicon)")
    parser.add_argument("--out",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    if not args.check and platform.system()=="Darwin" and platform.machine()=="arm64":
        memory=subprocess.run(["/usr/sbin/sysctl","-n","hw.memsize"],capture_output=True,text=True)
        if memory.stdout.strip().isdigit() and int(memory.stdout)>=48*1024**3:
            CONFIG["metal"].update(vram_gib=26,sampler_host_gib=5,encoder_host_gib=12)
    cli=Path(os.environ.get("MISHKA_CLI",ROOT/"engine/sd-cli")).resolve()
    models=Path(os.environ.get("MISHKA_MODELS",ROOT/"models")).expanduser().resolve()
    encoder=Path(os.environ.get("MISHKA_TE",models/TEXT)).expanduser().resolve()
    if not args.check and not all(p.is_file() for p in [cli,models/DIT,models/VAE,encoder]):
        parser.error("Install the engine and the three model files listed in README.md")
    dest=args.out.resolve()/(args.scene+"-"+args.length)
    with (tempfile.TemporaryDirectory() if args.check else nullcontext(dest)) as work:
        out=Path(work)
        out.mkdir(parents=True,exist_ok=True)
        if not args.check:
            import fcntl
            lock=(out/".lock").open("a+")
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            inputs=[ROOT/f for f in ("cards.json","beats.json","settings.json","sample.dgl","decode.dgl","graphs.py","render.py","export.py","stages.py","silence.npy")]
            signature=dict(sources=[sha(p) for p in inputs],weights=[sha(p) for p in (models/DIT,models/VAE,encoder)],engine=sha(cli))
            signature.update(encoder_device=args.encoder_device,metal_limits=CONFIG["metal"].copy())
            marker=out/"inputs.json"
            if marker.exists() and json.loads(marker.read_text("utf8"))!=signature:
                raise ValueError("Inputs changed. Use --out with a fresh folder.")
            save(marker,signature)
        run(args,out,cards[args.scene],models,cli,encoder)
