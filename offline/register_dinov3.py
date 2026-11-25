#!/usr/bin/env python3
"""Register authorized DINOv3 ViT-S/16 weights in a portable offline bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from pixel_depth.comparison_models import build_comparison_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    args=p.parse_args()
    bundle=args.bundle.expanduser().resolve()
    source=args.checkpoint.expanduser().resolve()
    state=torch.load(source,map_location='cpu',weights_only=True)
    with torch.device('meta'):
        model,_=build_comparison_model('dinov3','small')
    expected=model.backbone.encoder.state_dict()
    if set(state)!=set(expected) or any(state[k].shape!=expected[k].shape for k in expected):
        p.error('Checkpoint does not match official DINOv3 ViT-S/16 LVD-1689M tensor schema')
    relative='pretrained/dinov3_vits16.pth'
    destination=bundle/relative
    if destination!=source:
        if destination.exists():p.error('Destination already exists; avoid overwriting an existing checkpoint')
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
    h=hashlib.sha256()
    with destination.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    item=dict(path=relative,bytes=destination.stat().st_size,sha256=h.hexdigest())
    manifest_path=bundle/'ASSETS.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['files']=[v for v in manifest['files'] if v['path']!=relative]+[item]
    manifest['pending']=[v for v in manifest.get('pending',[]) if not v.startswith(relative)]
    manifest['total_bytes']=sum(v['bytes'] for v in manifest['files'])
    temp=manifest_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(manifest,indent=2)+'\n')
    temp.replace(manifest_path)
    print(json.dumps(item,indent=2))


if __name__=='__main__':main()
