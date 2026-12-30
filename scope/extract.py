"""Extract unnormalized OpenAI CLIP ViT-B/16 CLS features at completed 1 Hz frames."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from decord import VideoReader, cpu
import clip
from .data import read, feature_path

CLIP_SHA256='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--clip-checkpoint',type=Path)
    p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args();torch.set_num_threads(4)
    if a.clip_checkpoint:
        digest=hashlib.sha256(a.clip_checkpoint.read_bytes()).hexdigest()
        if digest!=CLIP_SHA256:raise ValueError('Expected the original OpenAI ViT-B/16 checkpoint')
    model,transform=clip.load(str(a.clip_checkpoint) if a.clip_checkpoint else 'ViT-B/16',device=a.device,jit=False)
    model.eval().requires_grad_(False)
    for row in read(a.manifest):
        output=feature_path(a.output_dir,row['video_id']);output.parent.mkdir(parents=True,exist_ok=True)
        if output.exists():
            with np.load(output,allow_pickle=False) as old:
                if str(old['video_id'])!=row['video_id'] or str(old['checkpoint_sha256'])!=CLIP_SHA256:
                    raise ValueError('Existing feature cache has different provenance')
            continue
        video=VideoReader(str(row['video_path']),ctx=cpu(0),num_threads=3)
        fps=float(video.get_avg_fps())
        if len(video)!=row['frame_count'] or not np.isclose(fps,row['fps'],rtol=1e-5):
            raise ValueError('Source video frame axis differs: '+row['video_id'])
        times=np.arange(1.,row['duration'],1.)
        ids=np.floor(times*fps).astype(np.int64)-1
        observed=(ids+1)/fps
        values=[]
        for start in range(0,len(ids),a.batch_size):
            arrays=video.get_batch(ids[start:start+a.batch_size]).asnumpy()
            images=torch.stack([transform(Image.fromarray(x)) for x in arrays]).to(a.device)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=str(a.device).startswith('cuda')):
                values.append(model.encode_image(images).half().cpu().numpy())
        x=np.concatenate(values) if values else np.empty((0,512),dtype=np.float16)
        if not np.isfinite(x).all() or np.any(observed>times+1e-9):raise ValueError('Invalid feature output')
        temp=output.with_name('.'+output.name+'.tmp.npz')
        np.savez(temp,features=x,decision_time=times,observed_until=observed,video_id=row['video_id'],checkpoint_sha256=CLIP_SHA256)
        temp.replace(output)
        print(row['video_id'],len(x),flush=True)
if __name__=='__main__':main()
