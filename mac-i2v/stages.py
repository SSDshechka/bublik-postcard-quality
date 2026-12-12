"""Verify assets and resume a window only when its graph and output still match."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

from graphs import CONFIG


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda:src.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def save(path,value):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)


def stage(folder,name,graph,outputs,validate,cli,check=False,cpu=False,encoder=False):
    folder.mkdir(parents=True,exist_ok=True)
    script=folder/(name+".dgl")
    script.write_text(graph,encoding="utf8")
    marker=folder/(name+".done.json")
    graph_hash=sha(script)
    limits=CONFIG["metal"]
    cmd=[str(cli),"-M","dgl","--script",script.name,"--backend","cpu" if cpu else "metal",
         "--threads",str(limits["threads"]),"--mmap","--autodl","off","--max-ram",
         str(limits["encoder_host_gib"] if cpu or encoder else limits["sampler_host_gib"])]
    if not cpu:
        cmd+=["--max-vram",f'metal={limits["vram_gib"]}',"--flash-attn","diffusion=on","--auto-fit","off","-v"]
    if check:
        subprocess.run(cmd+["--check"],cwd=folder,check=True,stdout=subprocess.DEVNULL)
        return
    paths=[folder/s for s in outputs]
    if marker.exists():
        data=json.loads(marker.read_text("utf8"))
        if data["graph"]!=graph_hash or data["sha256"]!=[sha(p) for p in paths]:
            raise ValueError(f"Changed checkpoint {marker}; use a new output folder")
        return
    started=time.monotonic()
    print(f"{folder.name}/{name}",flush=True)
    with (folder/(name+".log")).open("wb") as log:
        subprocess.run(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    validate(*paths)
    save(marker,dict(graph=graph_hash,seconds=round(time.monotonic()-started,2),sha256=[sha(p) for p in paths]))
