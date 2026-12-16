#!/usr/bin/env python3
"""Register authorized DINOv3 ViT-S/16 weights in a portable offline bundle.

Checks that the checkpoint has exactly the tensor names/shapes of the official
DINOv3 Small encoder, copies it to <bundle>/pretrained/dinov3_vits16.pth (never
overwriting) and records its size and SHA-256 in <bundle>/ASSETS.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from pixel_depth.comparison.backbones import build_comparison_model

RELATIVE_PATH = 'pretrained/dinov3_vits16.pth'


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    args = parser.parse_args()
    bundle = args.bundle.expanduser().resolve()
    source = args.checkpoint.expanduser().resolve()

    # Compare against the official architecture built on the meta device (no memory).
    state = torch.load(source, map_location='cpu', weights_only=True)
    with torch.device('meta'):
        model, _ = build_comparison_model('dinov3', 'small')
    expected = model.backbone.encoder.state_dict()
    if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected):
        parser.error('Checkpoint does not match official DINOv3 ViT-S/16 LVD-1689M tensor schema')

    destination = bundle / RELATIVE_PATH
    if destination != source:
        if destination.exists():
            parser.error('Destination already exists; avoid overwriting an existing checkpoint')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    item = dict(path=RELATIVE_PATH, bytes=destination.stat().st_size, sha256=file_sha256(destination))
    manifest_path = bundle / 'ASSETS.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files'] = [entry for entry in manifest['files'] if entry['path'] != RELATIVE_PATH] + [item]
    manifest['pending'] = [entry for entry in manifest.get('pending', []) if not entry.startswith(RELATIVE_PATH)]
    manifest['total_bytes'] = sum(entry['bytes'] for entry in manifest['files'])
    temporary = manifest_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(manifest_path)
    print(json.dumps(item, indent=2))


if __name__ == '__main__':
    main()
