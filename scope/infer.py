"""Generate causal, timestamped SCOPE score streams from frozen CLIP features."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import SCOPE
from .data import Features, read, validity

def load_model(checkpoint, device):
    content = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = SCOPE()
    model.load_state_dict(content.get('state_dict', content.get('model', content)), strict=True)
    return model.to(device).eval()

@torch.inference_mode()
def score_video(model, row, features, device, batch_size=128):
    seq, times, observed = features.get(row)
    result = [dict(video_id=row['video_id'], decision_time=0., observed_until=0., score=0.)]
    for start in range(0, len(seq), batch_size):
        ends = np.arange(start, min(start+batch_size,len(seq)))
        x = torch.from_numpy(features.windows(row, ends)).to(device)
        out = model(x, validity(ends,device))
        values = out['logits'].double().sigmoid().cpu().tolist()
        for end, score in zip(ends, values):
            result.append(dict(video_id=row['video_id'],decision_time=float(times[end]),observed_until=float(observed[end]),score=score))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args();torch.set_num_threads(4)
    model=load_model(a.checkpoint,a.device);features=Features(a.features)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=a.output.with_name('.'+a.output.name+'.tmp')
    with temporary.open('w',encoding='utf-8') as stream:
        for row in read(a.manifest):
            for record in score_video(model,row,features,a.device,a.batch_size):
                stream.write(json.dumps(record)+'\n')
    temporary.replace(a.output)
    print(str(a.output))
if __name__=='__main__':main()
