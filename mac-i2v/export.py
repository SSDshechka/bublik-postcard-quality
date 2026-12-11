"""Decode one common motion timeline with context on both sides of each boundary."""
import json
import math
import subprocess

import numpy as np

from graphs import decoder
from stages import stage


def probe(path,frames):
    cmd=["ffprobe","-v","error","-count_frames","-show_streams","-of","json",str(path)]
    item,=json.loads(subprocess.check_output(cmd))["streams"]
    if (item["width"],item["height"],item["r_frame_rate"],int(item["nb_read_frames"]))!=(576,1024,"30/1",frames):
        raise ValueError(f"Wrong native output: {path}")


def export(out,pieces,frames,models,cli):
    timeline=np.concatenate([x if i==0 else x[:,:,3:] for i,x in enumerate(pieces)],axis=2)
    last=math.ceil((frames-1)/8)
    if timeline.shape!=(1,128,last+1,32,18):
        raise ValueError(f"Wrong shared timeline {timeline.shape}")
    filters=[]
    args=[]
    for i,start in enumerate(range(0,frames,80)):
        end=min(start+80,frames)
        lo=max(0,(start//8-6)//3*3)
        hi=min(last,math.ceil((end/8+6)/3)*3)
        folder=out/f"decode-{i}"
        folder.mkdir(exist_ok=True)
        np.save(folder/"performance.npy",timeline[:,:,lo:hi+1])
        stage(folder,"decode",decoder(models),["performance.avi"],lambda p:probe(p,(hi-lo)*8+1),cli)
        args+=["-i",str(folder/"performance.avi")]
        first=start-lo*8
        filters.append(f"[{i}:v]trim=start_frame={first}:end_frame={first+end-start},setpts=PTS-STARTPTS[v{i}]")
    n=len(filters)
    filters.append("".join(f"[v{i}]" for i in range(n))+f"concat=n={n}:v=1:a=0[v]")
    part=out/"master.partial.mp4"
    subprocess.run(["ffmpeg","-y","-nostdin","-v","error",*args,"-filter_complex",";".join(filters),
                    "-map","[v]","-an","-c:v","libx264","-crf","14","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(part)],check=True)
    probe(part,frames)
    part.replace(out/"master.mp4")
