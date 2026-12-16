#!/usr/bin/env python3
"""Verify portable offline assets without attempting any network access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT.parent)
    parser.add_argument('--hashes', action='store_true', help='Read every asset to verify SHA-256')
    parser.add_argument('--allow-missing-dinov3', action='store_true')
    args = parser.parse_args()
    root = args.bundle.expanduser().resolve()
    manifest = json.loads((root/'ASSETS.json').read_text())
    missing, damaged = [], []
    for item in manifest['files']:
        path = (root/item['path']).resolve()
        if not path.is_relative_to(root): raise ValueError('Asset path escapes bundle')
        if not path.is_file():
            missing.append(item['path'])
            continue
        if path.stat().st_size != item['bytes']:
            damaged.append(item['path'])
            continue
        if args.hashes:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(8*1024**2), b''): h.update(chunk)
            if h.hexdigest() != item['sha256']: damaged.append(item['path'])
    from pixel_depth.data.nyu import SPLITS_SHA256, sha256
    splits = root/'nyuv2/downloads/splits.mat'
    if splits.is_file() and sha256(splits) != SPLITS_SHA256: damaged.append('NYUv2 split checksum')
    from pixel_depth.comparison.backbones import build_comparison_model
    from pixel_depth.comparison.pixelumm import pixelumm_key_map
    from torch.distributed.checkpoint import FileSystemReader
    import torch
    metadata = root/'pretrained/S8-F22-R05/model/.metadata'
    if metadata.is_file():
        schema = FileSystemReader(str(metadata.parent)).read_metadata().state_dict_metadata
        with torch.device('meta'):
            model, _ = build_comparison_model('pixel_depth', pixel_preset='pixelumm_8b')
        mapping = pixelumm_key_map(model.backbone)
        state = model.backbone.state_dict()
        for target, source in mapping.items():
            if source not in schema or tuple(schema[source].size) != tuple(state[target].shape):
                damaged.append('PixelUMM schema: '+source)
    dino3 = root/'pretrained/dinov3_vits16.pth'
    if not dino3.is_file() and not args.allow_missing_dinov3: missing.append('pretrained/dinov3_vits16.pth (authorized Meta weights)')
    if dino3.is_file() and not any(item['path'] == 'pretrained/dinov3_vits16.pth' for item in manifest['files']):
        missing.append('DINOv3 SHA-256 not registered in ASSETS.json; run deucalion/register_dinov3.py')
    result = {'asset_files':len(manifest['files']), 'hashes_checked':args.hashes,
        'missing':missing,'damaged':damaged,'dinov3_present':dino3.is_file(),
        'complete_matrix_ready':not missing and not damaged and dino3.is_file()}
    print(json.dumps(result, indent=2))
    if missing or damaged: raise SystemExit(2)


if __name__ == '__main__': main()
