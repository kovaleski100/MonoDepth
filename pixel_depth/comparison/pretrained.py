# SPDX-License-Identifier: Apache-2.0
"""Explicit pretrained sources, integrity tracking and strict weight transfer."""
import hashlib
import json
import os
from pathlib import Path
import torch


def _sha256_uncached(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            value.update(block)
    return value.hexdigest()


def _hash_cache_file():
    root = os.environ.get('PIXEL_DEPTH_CACHE') or Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')/'pixel-depth'
    return Path(root)/'sha256.json'


def sha256(path):
    """SHA-256 of a file, cached by (resolved path, size, mtime).

    Multi-GB checkpoints are hashed once; any rewrite changes size or mtime and
    invalidates the entry. Set PIXEL_DEPTH_CACHE to move the cache; an
    unwritable cache only disables caching.
    """
    path = Path(path).resolve()
    stat = path.stat()
    key = str(path)
    cache_file = _hash_cache_file()
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    entry = cache.get(key)
    if entry and entry.get('size') == stat.st_size and entry.get('mtime_ns') == stat.st_mtime_ns:
        return entry['sha256']
    digest = _sha256_uncached(path)
    cache[key] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': digest}
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_file.with_suffix(f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(cache, indent=1))
        temporary.replace(cache_file)
    except OSError:
        pass
    return digest


def checkpoint_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f'Pretrained checkpoint missing: {path}')
    if not (path/'__SAVE_COMPLETE').is_file():
        raise ValueError(f'Incomplete official PixelUMM checkpoint: {path}/__SAVE_COMPLETE missing')
    if (path/'model.safetensors').is_file():
        return [path/'__SAVE_COMPLETE', path/'model.safetensors']
    from torch.distributed.checkpoint import FileSystemReader
    reader = FileSystemReader(str(path/'model'))
    metadata = reader.read_metadata()
    needed = {}
    for item in metadata.storage_data.values():
        needed[item.relative_path] = max(needed.get(item.relative_path, 0), item.offset + item.length)
    if not needed:
        raise ValueError('Empty PixelUMM DCP metadata')
    for name, minimum in needed.items():
        shard = (path/'model'/name).resolve()
        if not shard.is_relative_to((path/'model').resolve()):
            raise ValueError('Checkpoint shard outside its model directory')
        if not shard.is_file() or shard.stat().st_size < minimum:
            raise ValueError(f'Missing/truncated PixelUMM checkpoint shard: {shard}')
    return [path/'__SAVE_COMPLETE', path/'model'/'.metadata', *[path/'model'/n for n in sorted(needed)]]


def source_metadata(spec, base=Path('.'), verify_hash=True):
    spec = dict(spec)
    if spec.get('scope') not in ('encoder', 'backbone', 'model', 'pixelumm_und', 'depth_anything_v2'):
        raise ValueError('Pretrained scope must be encoder, backbone, model, pixelumm_und or depth_anything_v2')
    if not spec.get('source') or not spec.get('pretraining_data'):
        raise ValueError('Each pretrained source needs source and pretraining_data for provenance')
    path = Path(spec['path']).expanduser()
    path = (base/path).resolve() if not path.is_absolute() else path.resolve()
    spec['path'] = str(path)
    if verify_hash:
        files = checkpoint_files(path)
        hashes = {str(file.relative_to(path)) if path.is_dir() else file.name: sha256(file) for file in files}
        spec['sha256'] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        spec['files_sha256'] = hashes
    return spec


def read_manifest(path, verify_hash=True):
    path = Path(path).expanduser().resolve()
    sources = json.loads(path.read_text())
    return {name: source_metadata(spec, path.parent, verify_hash) for name, spec in sources.items()}


def _read_selected(path, expected, allow_extra=False):
    """Read only requested official UND tensors; avoid loading GEN/text weights."""
    path = Path(path)
    if path.is_dir():
        checkpoint_files(path)
        if (path/'model.safetensors').is_file():
            path = path/'model.safetensors'
        else:
            from torch.distributed.checkpoint import FileSystemReader, load, DefaultLoadPlanner
            reader = FileSystemReader(str(path/'model'))
            schema = reader.read_metadata().state_dict_metadata
            if not allow_extra and set(schema) != set(expected):
                raise ValueError('Unexpected pretrained DCP tensors')
            for key, target in expected.items():
                if key not in schema or tuple(schema[key].size) != tuple(target.shape):
                    raise ValueError(f'PixelUMM tensor missing or incompatible: {key}')
            state = {key: torch.empty_like(value, device='cpu') for key, value in expected.items()}
            load(state, storage_reader=reader, planner=DefaultLoadPlanner(allow_partial_load=True))
            return state
    if path.suffix == '.safetensors':
        from safetensors import safe_open
        with safe_open(str(path), framework='pt', device='cpu') as file:
            if not allow_extra and set(file.keys()) != set(expected):
                raise ValueError('Unexpected pretrained safetensors tensors')
            for key, target in expected.items():
                if key not in file.keys() or tuple(file.get_slice(key).get_shape()) != tuple(target.shape):
                    raise ValueError(f'Pretrained tensor missing or incompatible: {key}')
            return {key: file.get_tensor(key) for key in expected}
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state = saved.get('model', saved.get('state_dict', saved))
    if not isinstance(state, dict):
        raise ValueError('Expected a tensor state_dict in pretrained checkpoint')
    return state


# Present in the official checkpoints but never used by DPTHead.forward
# (refinenet4 has no lateral input); our DPT does not create it.
DAV2_UNUSED_PREFIX = 'depth_head.scratch.refinenet4.resConfUnit1.'


def apply_depth_anything_v2(model, spec):
    """Official Depth Anything V2 relative-depth checkpoint (depth_anything_v2_vit*.pth):
    `pretrained.*` -> DINOv2 encoder, `depth_head.*` -> DPT, both strict. Only the
    ZoeDepth bins (if any) stay random, as in the Depth Anything metric pipeline."""
    if not hasattr(model.backbone, 'encoder'):
        raise ValueError('Depth Anything V2 weights require the dav2 architecture')
    dpt = getattr(model.head, 'dpt', model.head)
    parts = {'pretrained.': model.backbone.encoder, 'depth_head.': dpt}
    expected = {prefix+key: value for prefix, module in parts.items() for key, value in module.state_dict().items()}
    source = _read_selected(spec['path'], expected)
    missing = [key for key in expected if key not in source]
    mismatched = [key for key in expected if key in source and (not isinstance(source[key], torch.Tensor)
                  or source[key].shape != expected[key].shape)]
    unexpected = [key for key in source if key not in expected and not key.startswith(DAV2_UNUSED_PREFIX)]
    if missing or mismatched or unexpected:
        raise ValueError(f'Incompatible Depth Anything V2 weights: missing={missing[:8]}, shapes={mismatched[:8]}, '
                         f'unexpected={sorted(unexpected)[:8]}. No partial loading or random fallback.')
    for prefix, module in parts.items():
        module.load_state_dict({key[len(prefix):]: source[key] for key in expected if key.startswith(prefix)}, strict=True)
    return {'scope': spec['scope'], 'loaded_tensors': len(expected),
            'loaded_parameters': sum(p.numel() for module in parts.values() for p in module.parameters()),
            'head_initialization': 'pretrained DPT (Depth Anything V2); ZoeDepth bins from scratch'
                                   if dpt is not model.head else 'pretrained DPT (Depth Anything V2)',
            'source': spec['source'], 'pretraining_data': spec['pretraining_data']}


def apply_pretrained(model, architecture, spec):
    scope = spec['scope']
    if (scope == 'depth_anything_v2') != (architecture == 'dav2'):
        raise ValueError('The dav2 architecture uses exactly the depth_anything_v2 scope (and vice versa)')
    if scope == 'depth_anything_v2':
        return apply_depth_anything_v2(model, spec)
    if scope == 'pixelumm_und':
        from .pixelumm import PixelUMMDepthBackbone, pixelumm_key_map
        if architecture != 'pixel_depth' or not isinstance(model.backbone, PixelUMMDepthBackbone):
            raise ValueError('Official PixelUMM weights require --pixel-depth-preset pixelumm_8b')
        target = model.backbone
        mapping = pixelumm_key_map(target)
    else:
        target = model if scope == 'model' else model.backbone
        if scope == 'encoder':
            if not hasattr(model.backbone, 'encoder'):
                raise ValueError('encoder scope requires a DINO/DA3 backbone')
            target = model.backbone.encoder
        mapping = {key: key for key in target.state_dict()}
    expected = target.state_dict()
    source = _read_selected(spec['path'], {mapping[k]: v for k, v in expected.items()},
                            allow_extra=scope == 'pixelumm_und')
    missing = [name for name in mapping.values() if name not in source]
    mismatched = [key for key, original in mapping.items() if original in source
                  and (not isinstance(source[original], torch.Tensor) or source[original].shape != expected[key].shape)]
    unexpected = set(source) - set(mapping.values()) if scope != 'pixelumm_und' else set()
    if missing or mismatched or unexpected:
        raise ValueError(f'Incompatible pretrained weights: missing={missing[:8]}, shapes={mismatched[:8]}, '
                         f'unexpected={sorted(unexpected)[:8]}. No partial loading or random fallback.')
    # Every target tensor is validated before any parameter is modified.
    target.load_state_dict({key: source[original] for key, original in mapping.items()}, strict=True)
    return {'scope': scope, 'loaded_tensors': len(mapping),
            'loaded_parameters': sum(p.numel() for p in target.parameters()),
            'head_initialization': 'pretrained' if scope == 'model' else 'scratch',
            'source': spec['source'], 'pretraining_data': spec['pretraining_data']}
