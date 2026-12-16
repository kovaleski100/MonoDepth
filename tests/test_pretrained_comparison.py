"""Transfer, six independent runs, deterministic resume and mode-separated reports."""
from argparse import Namespace
from dataclasses import asdict, replace
import json
import pytest
import torch
from pixel_depth.comparison.backbones import build_comparison_model, load_comparison_checkpoint
from train import main, train_one
from pixel_depth.comparison.report import summarize
from pixel_depth.model import PixelDepth
from pixel_depth.comparison.pixelumm import PixelUMMDepthBackbone, pixelumm_key_map
from pixel_depth.comparison.pretrained import apply_pretrained, source_metadata, read_manifest
from test_comparison import nyu_fixture


@pytest.mark.parametrize('architecture', ['dinov2', 'dinov3'])
def test_official_encoder_gradient_native_patch_and_shared_head(architecture):
    torch.manual_seed(42)
    model, cfg = build_comparison_model(architecture, 'tiny', True)
    torch.manual_seed(42)
    pixel, _ = build_comparison_model('pixel_depth', 'tiny', True)
    for key, value in model.head.state_dict().items():
        torch.testing.assert_close(value, pixel.head.state_dict()[key], rtol=0, atol=0)
    pred = model(torch.randn(1, 3, 29, 43))['depth']
    assert pred.shape == (1, 1, 29, 43)
    assert torch.isfinite(pred).all()
    pred.mean().backward()
    assert model.backbone.encoder.patch_embed.proj.weight.grad.abs().sum() > 0
    assert cfg['patch_size'] == (16 if architecture == 'dinov3' else 14)


def source(tmp_path, architecture, model):
    scope = 'encoder' if architecture in ('dinov2', 'dinov3') else 'backbone'
    target = model.backbone.encoder if scope == 'encoder' else model.backbone
    path = tmp_path/f'{architecture}-synthetic-pretrained.pt'
    torch.save(target.state_dict(), path)
    return source_metadata({'path': str(path), 'scope': scope,
        'source': 'synthetic integration-test fixture, not learned pretrained weights',
        'pretraining_data': 'synthetic only'})


@pytest.mark.parametrize('optimizer', ['adamw', 'adafactor'])
def test_six_runs_load_weights_update_backbone_resume_and_generate_gallery(tmp_path, nyu_fixture, optimizer):
    from pixel_depth.comparison.gallery import export_visual_comparison
    mat, _, split = nyu_fixture
    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=True,
        epochs=1, batch_size=1, accumulate=2, workers=0, height=28, width=42,
        lr=1e-4, finetune_lr=1e-5, weight_decay=.01, resume=False, pixel_depth_preset='matched', optimizer=optimizer)
    architectures = ('dinov2', 'pixel_depth', 'dinov3')
    rows, specs, original = [], {}, {}
    for arch in architectures:
        torch.manual_seed(123)  # independent source initialization, different from training seed
        model, _ = build_comparison_model(arch, 'tiny')
        specs[arch] = source(tmp_path, arch, model)
        original[arch] = {k: v.clone() for k, v in model.state_dict().items()}
    for mode in ('scratch', 'finetune'):
        for arch in architectures:
            result = train_one(args, arch, 42, split, mat, tmp_path/'runs', mode,
                               specs[arch] if mode == 'finetune' else None)
            rows.append(result)
            directory = tmp_path/'runs'/f'{arch}{"-finetune" if mode == "finetune" else ""}-seed42'
            saved = torch.load(directory/'best.pt', weights_only=True)
            assert saved['signature']['initialization'] == mode
            expected_lr = ({'head': args.lr, 'backbone': args.lr} if mode == 'scratch'
                           else {'head': args.lr, 'backbone': args.finetune_lr})
            assert saved['signature']['lr'] == expected_lr
            assert saved['signature']['adaptation'] == 'full'
            assert result['optimizer_steps'] == 1
            if mode == 'finetune':
                key = 'backbone.encoder.patch_embed.proj.weight' if arch != 'pixel_depth' else 'backbone.patch_embed.weight'
                assert not torch.equal(saved['model'][key], original[arch][key])
                metadata = json.loads((directory/'run.json').read_text())
                assert metadata['pretrained_transfer']['loaded_tensors'] > 0
                assert metadata['pretrained_transfer']['head_initialization'] == 'scratch'
                args.resume = True
                assert train_one(args, arch, 42, split, mat, tmp_path/'runs', mode, specs[arch]) == result
                args.resume = False
    report = summarize(rows, tmp_path)
    assert set(report) == {'scratch', 'finetune', 'finetune_vs_scratch'}
    assert len(report['finetune_vs_scratch']) == 3
    assert len((tmp_path/'comparison.csv').read_text().splitlines()) == 7
    gallery = export_visual_comparison(mat, split, tmp_path/'runs', tmp_path/'visuals', [42], count=1,
                architectures=architectures, initializations=('scratch', 'finetune'))
    assert len(gallery['examples']) == 2
    assert gallery['examples'][0]['sample_index'] == gallery['examples'][1]['sample_index']
    # Inference checkpoints contain all weights and work after removing the source.
    for arch in architectures:
        from pathlib import Path
        Path(specs[arch]['path']).unlink()
        model = load_comparison_checkpoint(tmp_path/'runs'/f'{arch}-finetune-seed42'/'best.pt')
        assert model(torch.zeros(1, 3, 28, 42))['depth'].shape == (1, 1, 28, 42)


def test_strict_transfer_validates_every_tensor_before_mutation(tmp_path):
    model, _ = build_comparison_model('dinov3', 'tiny')
    spec = source(tmp_path, 'dinov3', model)
    weights = torch.load(spec['path'], weights_only=True)
    weights['cls_token'] = torch.zeros(1, 1, 99)
    weights['storage_tokens'].fill_(99)
    torch.save(weights, spec['path'])
    original = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError, match='Incompatible pretrained'):
        apply_pretrained(model, 'dinov3', spec)
    for k, v in original.items():
        torch.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)


def test_no_random_fallback_and_no_download_when_sources_missing(tmp_path):
    with pytest.raises(ValueError, match='Missing pretrained'):
        train_one(Namespace(), 'dinov3', 42, {}, None, tmp_path, 'finetune')
    with pytest.raises(SystemExit):
        main(['--work-dir', str(tmp_path/'absent'), '--device', 'cpu', '--initializations', 'finetune'])
    assert not (tmp_path/'absent').exists()


def test_manifest_paths_hashes_and_pixelumm_preset_guard(tmp_path):
    path = tmp_path/'source.pt'
    torch.save({'x': torch.ones(1)}, path)
    spec = dict(path='source.pt', scope='pixelumm_und', source='nvidia/PixelUMM', pretraining_data='official upstream data')
    manifest = tmp_path/'sources.json'
    manifest.write_text(json.dumps({'pixel_depth': spec}))
    first = read_manifest(manifest)['pixel_depth']
    assert first['path'] == str(path)
    torch.save({'x': torch.zeros(1)}, path)
    assert read_manifest(manifest)['pixel_depth']['sha256'] != first['sha256']
    with pytest.raises(SystemExit):
        main(['--work-dir', str(tmp_path/'absent'), '--device', 'cpu', '--models', 'pixel_depth',
              '--initializations', 'finetune', '--pretrained-manifest', str(manifest)])
    assert not (tmp_path/'absent').exists()


def small_official_adapter():
    model, _ = build_comparison_model('pixel_depth', 'tiny')
    cfg = replace(model.config, patch_size=16)
    return PixelDepth(cfg, backbone_cls=PixelUMMDepthBackbone)


def test_official_pixelumm_und_mapping_normalization_and_new_decoder(tmp_path):
    model = small_official_adapter()
    assert not hasattr(model.backbone, 'camera_token')
    mapping = pixelumm_key_map(model.backbone)
    assert mapping['layers.0.gate_proj.weight'] == 'language_model.model.layers.0.mlp.gate_proj.weight'
    assert mapping['patch_embed.weight'] == 'pixel_patch_embed.proj.weight'
    original_head = {k: v.clone() for k, v in model.head.state_dict().items()}
    weights = {original: torch.randn_like(model.backbone.state_dict()[key])*.02 for key, original in mapping.items()}
    weights['language_model.lm_head.weight'] = torch.ones(1)  # intentionally excluded non-UND branch
    path = tmp_path/'official-schema-fixture.pt'
    torch.save(weights, path)
    spec = source_metadata(dict(path=str(path), scope='pixelumm_und', source='synthetic official-schema fixture', pretraining_data='synthetic'))
    loaded = apply_pretrained(model, 'pixel_depth', spec)
    assert loaded['loaded_tensors'] == len(mapping)
    for key, original in mapping.items():
        torch.testing.assert_close(model.backbone.state_dict()[key], weights[original])
    for key, value in model.head.state_dict().items():
        torch.testing.assert_close(value, original_head[key], rtol=0, atol=0)
    observed = []
    hook = model.backbone.patch_embed.register_forward_pre_hook(lambda module, args: observed.append(args[0].detach()))
    # White input under ImageNet normalization must become +1 for official PixelUMM.
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    rgb = (torch.ones(1, 3, 16, 32)-mean)/std
    out = model(rgb)['depth']
    hook.remove()
    torch.testing.assert_close(observed[0], torch.ones_like(observed[0]), rtol=0, atol=2e-7)
    assert out.shape == (1, 1, 16, 32)
    out.mean().backward()
    assert all(p.grad is not None for p in model.backbone.parameters())


def test_official_pixelumm_partial_dcp_loading(tmp_path):
    from torch.distributed.checkpoint import save
    model = small_official_adapter()
    mapping = pixelumm_key_map(model.backbone)
    weights = {original: torch.randn_like(model.backbone.state_dict()[key])*.02 for key, original in mapping.items()}
    weights['language_model.lm_head.weight'] = torch.ones(2, 2)
    directory = tmp_path/'S8-F22-R05'
    directory.mkdir()
    save(weights, checkpoint_id=str(directory/'model'))
    (directory/'__SAVE_COMPLETE').touch()
    spec = source_metadata(dict(path=str(directory), scope='pixelumm_und', source='synthetic DCP fixture', pretraining_data='synthetic'))
    apply_pretrained(model, 'pixel_depth', spec)
    for key, original in mapping.items():
        torch.testing.assert_close(model.backbone.state_dict()[key], weights[original])


def test_summary_requires_paired_architectures_for_each_seed(tmp_path):
    rows = []
    for seed, arch in ((42, 'dinov2'), (42, 'dinov3'), (43, 'dinov2')):
        rows.append(dict(architecture=arch, initialization='finetune', seed=seed, raw_abs_rel=.2))
    with pytest.raises(ValueError, match='Missing/duplicate'):
        summarize(rows, tmp_path)


def test_pixelumm_preset_matches_pinned_official_qwen3_config():
    from pathlib import Path
    from pixel_depth.comparison.backbones import comparison_config
    upstream = json.loads((Path(__file__).resolve().parents[1]/'configs/model/qwen3_8b_upstream.json').read_text())
    cfg = comparison_config('small', architecture='pixel_depth', pixel_preset='pixelumm_8b')
    for ours, theirs in [('hidden_size', 'hidden_size'), ('intermediate_size', 'intermediate_size'),
            ('num_layers', 'num_hidden_layers'), ('num_attention_heads', 'num_attention_heads'),
            ('num_key_value_heads', 'num_key_value_heads'), ('head_dim', 'head_dim'), ('rms_norm_eps', 'rms_norm_eps')]:
        assert getattr(cfg, ours) == upstream[theirs]
    assert cfg.patch_size == 16 and cfg.out_layers[-1] == cfg.num_layers-1


def test_adafactor_interrupted_finetune_resumes_after_moving_source(tmp_path, nyu_fixture, monkeypatch):
    import train as compare
    from pathlib import Path
    import shutil
    mat, _, split = nyu_fixture
    model, _ = build_comparison_model('dinov3', 'tiny')
    spec = source(tmp_path, 'dinov3', model)
    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=True,
        epochs=2, batch_size=1, accumulate=2, workers=0, height=28, width=42,
        lr=1e-4, finetune_lr=1e-5, weight_decay=.01, resume=False,
        pixel_depth_preset='matched', optimizer='adafactor')
    compare.train_one(args, 'dinov3', 42, split, mat, tmp_path/'full', 'finetune', spec)
    evaluate_original = compare.evaluate
    calls = 0
    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('Interrupted')
        return evaluate_original(*args, **kwargs)
    monkeypatch.setattr(compare, 'evaluate', interrupt)
    with pytest.raises(RuntimeError, match='Interrupted'):
        compare.train_one(args, 'dinov3', 42, split, mat, tmp_path/'interrupted', 'finetune', spec)
    monkeypatch.setattr(compare, 'evaluate', evaluate_original)
    moved = tmp_path/'new-server'
    moved.mkdir()
    shutil.move(spec['path'], moved/Path(spec['path']).name)
    spec = dict(spec, path=str(moved/Path(spec['path']).name))
    args.resume = True
    compare.train_one(args, 'dinov3', 42, split, mat, tmp_path/'interrupted', 'finetune', spec)
    full = torch.load(tmp_path/'full/dinov3-finetune-seed42/last.pt', weights_only=True)
    resumed = torch.load(tmp_path/'interrupted/dinov3-finetune-seed42/last.pt', weights_only=True)
    for key in full['model']:
        torch.testing.assert_close(full['model'][key], resumed['model'][key], rtol=0, atol=0)
    assert full['steps'] == resumed['steps'] == 2


def test_real_8b_memory_accounting_without_allocating_8b_weights():
    from pixel_depth.comparison.resources import model_resources
    adam = model_resources('pixel_depth', pixel_preset='pixelumm_8b', optimizer='adamw')
    factored = model_resources('pixel_depth', pixel_preset='pixelumm_8b', optimizer='adafactor')
    assert adam['parameters'] == factored['parameters'] > 6_000_000_000
    assert adam['training_bytes_lower_bound'] > 80*1024**3
    assert factored['training_bytes_lower_bound'] < 60*1024**3
    assert factored['checkpoint_peak_bytes_estimated'] < adam['checkpoint_peak_bytes_estimated']


def test_safetensors_encoder_transfer_and_rejection_of_extra_tensors(tmp_path):
    from safetensors.torch import save_file
    model, _ = build_comparison_model('dinov3', 'tiny')
    state = model.backbone.encoder.state_dict()
    path = tmp_path/'encoder.safetensors'
    save_file(state, path)
    spec = source_metadata(dict(path=str(path), scope='encoder', source='synthetic', pretraining_data='synthetic'))
    target, _ = build_comparison_model('dinov3', 'tiny')
    apply_pretrained(target, 'dinov3', spec)
    for key, value in state.items():
        torch.testing.assert_close(value, target.backbone.encoder.state_dict()[key], rtol=0, atol=0)
    save_file(dict(state, unexpected=torch.ones(1)), path)
    with pytest.raises(ValueError, match='Unexpected pretrained'):
        apply_pretrained(target, 'dinov3', spec)
