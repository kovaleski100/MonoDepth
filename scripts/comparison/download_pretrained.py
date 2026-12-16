#!/usr/bin/env python3
"""Download explicit upstream checkpoints; never invoked implicitly by training."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlparse
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pixel_depth.data.nyu import download
from pixel_depth.comparison.pretrained import source_metadata

PIXELUMM_REVISION = '4bb3ce9a112e7e1c7d375b1c5bd64f54d259ecc8'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=('dinov2', 'dinov3', 'pixelumm', 'dav2'))
    parser.add_argument('--size', choices=('small', 'large'), default='small')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--url', help='Authorized direct DINOv3 URL obtained from Meta')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    tag = 'vits14' if args.size == 'small' else 'vitl14'
    if args.model == 'dinov2':
        name = f'dinov2_{tag}_pretrain.pth'
        url = f'https://dl.fbaipublicfiles.com/dinov2/dinov2_{tag}/{name}'
        path = output/name
        spec = dict(path=str(path), scope='encoder', source=url, pretraining_data='LVD-142M')
    elif args.model == 'dav2':
        if args.size != 'small':
            parser.error('dav2: only ViT-S (small) is wired into the comparison')
        name = 'depth_anything_v2_vits.pth'
        url = 'https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/' + name
        path = output/name
        spec = dict(path=str(path), scope='depth_anything_v2', source=url + ' (Apache-2.0)',
                    pretraining_data='Depth Anything V2 relative depth: 595K synthetic labeled images + '
                                     '62M pseudo-labeled real images (ViT-G teacher); encoder initialized from DINOv2')
    elif args.model == 'dinov3':
        path = output/('dinov3_vits16.pth' if args.size == 'small' else 'dinov3_vitl16.pth')
        if not args.url and not path.is_file() and not args.dry_run:
            parser.error('DINOv3 weights require Meta access: provide --url with your authorized LVD-1689M weights URL')
        if args.url:
            parsed = urlparse(args.url)
            if parsed.scheme != 'https' or not parsed.hostname:
                parser.error('--url deve ser um link HTTPS real dos pesos DINOv3 fornecido pela Meta; o texto de exemplo não é uma URL')
        url = args.url
        spec = dict(path=str(path), scope='encoder', source='facebookresearch/dinov3 LVD-1689M', pretraining_data='LVD-1689M')
    else:
        path = output/'S8-F22-R05'
        spec = dict(path=str(path), scope='pixelumm_und',
            source='nvidia/PixelUMM@'+PIXELUMM_REVISION+'/S8-F22-R05',
            pretraining_data='Official PixelUMM Stage 2 corpus; see upstream model card')
    # Do not print signed DINOv3 download URLs.
    print(json.dumps({'model': args.model, 'size': args.size, 'destination': str(path),
        'note': 'PixelUMM requires approximately 30.4 GB for this pinned upstream snapshot; fine-tuning needs substantially more storage/RAM/VRAM' if args.model == 'pixelumm' else 'Weights only; no training is started'}, indent=2))
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=True)
    if args.model == 'pixelumm':
        if not path.exists() and shutil.disk_usage(output).free < 32*1024**3:
            parser.error(f'PixelUMM: apenas {shutil.disk_usage(output).free/1024**3:.1f} GiB livres em {output}; use --output em um disco com pelo menos 32 GiB livres para os pesos. O treino precisa de espaço adicional.')
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id='nvidia/PixelUMM', revision=PIXELUMM_REVISION,
            local_dir=str(output), allow_patterns=['S8-F22-R05/__SAVE_COMPLETE', 'S8-F22-R05/model/*'])
    else:
        download(url, path)
    record = source_metadata(spec)
    key = 'pixel_depth' if args.model == 'pixelumm' else args.model
    manifest = output/f'{args.model}-source.json'
    manifest.write_text(json.dumps({key: record}, indent=2)+'\n')
    print(f'Source manifest: {manifest}')


if __name__ == '__main__':
    main()
