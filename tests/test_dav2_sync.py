"""Depth Anything V2 weights (encoder + DPT) and the NYU sync training frames."""
from argparse import Namespace
import json
import numpy as np
from PIL import Image
import pytest
import torch
from pixel_depth.comparison.backbones import build_comparison_model, load_comparison_checkpoint
from pixel_depth.comparison.pretrained import apply_pretrained, source_metadata
from pixel_depth.comparison.settings import run_setup
from pixel_depth.data.nyu_sync import NYUSyncDataset, base_scene, prepare_sync, read_sync_list
from train import parameter_groups, train_one
from test_comparison import nyu_fixture


def dav2_checkpoint(tmp_path, decoder='zoedepth'):
    """Official layout: pretrained.* + depth_head.* (+ the unused refinenet4.resConfUnit1)."""
    torch.manual_seed(7)
    source, _ = build_comparison_model('dav2', 'tiny', decoder=decoder)
    dpt = getattr(source.head, 'dpt', source.head)
    state = {**{'pretrained.'+k: v for k, v in source.backbone.encoder.state_dict().items()},
             **{'depth_head.'+k: v for k, v in dpt.state_dict().items()}}
    features = dpt.scratch.refinenet3.resConfUnit1.conv1.weight.shape[0]
    for conv in ('conv1', 'conv2'):
        state[f'depth_head.scratch.refinenet4.resConfUnit1.{conv}.weight'] = torch.zeros(features, features, 3, 3)
        state[f'depth_head.scratch.refinenet4.resConfUnit1.{conv}.bias'] = torch.zeros(features)
    path = tmp_path/'depth_anything_v2_synthetic.pth'
    torch.save(state, path)
    spec = source_metadata({'path': str(path), 'scope': 'depth_anything_v2',
                            'source': 'synthetic test fixture', 'pretraining_data': 'synthetic only'})
    return source, state, spec


@pytest.mark.parametrize('decoder', ['zoedepth', 'dpt'])
def test_dav2_loads_encoder_and_dpt_strictly(tmp_path, decoder):
    source, state, spec = dav2_checkpoint(tmp_path, decoder)
    torch.manual_seed(0)
    model, cfg = build_comparison_model('dav2', 'tiny', decoder=decoder)
    info = apply_pretrained(model, 'dav2', spec)
    dpt = getattr(model.head, 'dpt', model.head)
    for prefix, module in (('pretrained.', model.backbone.encoder), ('depth_head.', dpt)):
        for key, value in module.state_dict().items():
            torch.testing.assert_close(value, state[prefix+key], rtol=0, atol=0)
    assert info['loaded_tensors'] == len(state) - 4
    if decoder == 'zoedepth':   # the ZoeDepth bins are not in the checkpoint: still random
        assert not torch.equal(model.head.bins.conv2.weight, source.head.bins.conv2.weight)
    with pytest.raises(ValueError, match='exactly the depth_anything_v2'):
        apply_pretrained(build_comparison_model('dinov2', 'tiny')[0], 'dinov2', spec)
    broken = dict(state); broken.pop('depth_head.projects.0.weight')
    torch.save(broken, spec['path'])
    with pytest.raises(ValueError, match='missing'):
        apply_pretrained(model, 'dav2', spec)


def test_dav2_lr_groups_and_no_scratch():
    args = Namespace(lr=1.61e-4, head_lr=1.61e-4, finetune_lr=3.22e-6, decoder='zoedepth')
    setup = run_setup(args, 'dav2', 'finetune')
    assert setup['lr'] == {'head': 1.61e-4, 'backbone': 3.22e-6, 'dpt': 3.22e-6, 'bins': 1.61e-4}
    model, _ = build_comparison_model('dav2', 'tiny', decoder='zoedepth')
    groups = {g['name']: (g['lr'], sum(p.numel() for p in g['params'])) for g in parameter_groups(model, setup['lr'])}
    assert set(groups) == {'backbone', 'dpt', 'bins'}
    assert groups['dpt'] == (3.22e-6, sum(p.numel() for p in model.head.dpt.parameters()))
    assert run_setup(args, 'dav2', 'probe')['lr'] == {'head': 1.61e-4, 'dpt': 3.22e-6, 'bins': 1.61e-4}
    with pytest.raises(ValueError, match='scratch'):
        run_setup(args, 'dav2', 'scratch')
    assert build_comparison_model('dav2', 'small')[1]['out_layers'] == (2, 5, 8, 11)


def test_official_sync_list_and_scene_names():
    samples = read_sync_list()
    assert len(samples) == 24231 and samples[0] == ('kitchen_0028b/rgb_00045.jpg', 'kitchen_0028b/sync_depth_00045.png')
    assert base_scene('kitchen_0028b') == 'kitchen_0028' and base_scene('nyu_office_0') == 'nyu_office_0'
    assert sum(base_scene(rgb.split('/')[0]) == 'bookstore_0001' for rgb, _ in samples) == 1383


def make_sync(tmp_path, folders, frames=2):
    """Fake sync tree + list: RGB JPEG and 16-bit PNG depth in millimetres."""
    root, lines = tmp_path/'sync', []
    for f, folder in enumerate(folders):
        (root/folder).mkdir(parents=True)
        for i in range(frames):
            Image.fromarray(np.full((480, 640, 3), 40+f*30, np.uint8)).save(root/folder/f'rgb_{i:05d}.jpg')
            depth = np.full((480, 640), 1000+500*f, np.uint16); depth[:, :10] = 0   # zero = invalid border
            Image.fromarray(depth).save(root/folder/f'sync_depth_{i:05d}.png')
            lines.append(f'/{folder}/rgb_{i:05d}.jpg /{folder}/sync_depth_{i:05d}.png 518.8579')
    (tmp_path/'list.txt').write_text('\n'.join(lines)+'\n')
    return root, tmp_path/'list.txt'


def test_sync_excludes_validation_and_test_scenes_and_trains(tmp_path, nyu_fixture):
    mat, _, split = nyu_fixture       # scenes room_0..room_3; test = room_2, room_3
    val_scene = {0: 'room_0', 2: 'room_1'}[split['val'][0]]
    train_scene = 'room_1' if val_scene == 'room_0' else 'room_0'
    root, listing = make_sync(tmp_path, [train_scene+'a', train_scene+'b', val_scene+'a', 'room_2a', 'other_0007'])
    sync = prepare_sync(root, mat, split, tmp_path/'sync_train.json', list_path=listing)
    assert sync['info']['frames'] == 6 and sync['info']['excluded_frames'] == {'val': 2, 'test': 2}
    assert {rgb.split('/')[0] for rgb, _ in sync['samples']} == {train_scene+'a', train_scene+'b', 'other_0007'}
    sample = NYUSyncDataset(root, sync['samples'], (28, 42), full_target=True)[0]
    assert sample['image'].shape == (3, 28, 42) and sample['depth'].shape == (1, 480, 640)
    assert sample['depth'][0, 0, 20].item() == pytest.approx(1.0) and not sample['valid'][0, :, :10].any()
    with pytest.raises(FileNotFoundError):
        prepare_sync(tmp_path/'missing', mat, split, list_path=listing)

    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=False,
                     epochs=1, batch_size=2, accumulate=1, workers=0, height=28, width=42,
                     lr=1e-4, weight_decay=.01, resume=False, augment=True, loss='silog',
                     silog_lambda=.85, silog_sqrt=True, silog_batch=True, train_target='full',
                     lr_schedule='onecycle', clip_grad=.1, decoder='zoedepth', evaluation='zoedepth',
                     validate_every=1., train_data='sync', sync_dir=str(root), sync_data=sync, sync_info=sync['info'])
    result = train_one(args, 'dinov2', 42, split, mat, tmp_path/'runs')
    assert result['optimizer_steps'] == 3    # 6 frames / batch 2
    signature = json.loads((tmp_path/'runs/dinov2-seed42/run.json').read_text())['signature']
    assert signature['train_data'] == 'sync' and signature['sync_train']['frames'] == 6
    assert type(load_comparison_checkpoint(tmp_path/'runs/dinov2-seed42/best.pt').head).__name__ == 'ZoeDepthHead'


def test_sync_reads_straight_from_the_zip(tmp_path, nyu_fixture):
    """sync.zip of BTS (scenes under sync/) gives the same frames as the extracted folder."""
    import pickle, zipfile
    mat, _, split = nyu_fixture
    root, listing = make_sync(tmp_path, ['room_0a', 'room_1a', 'other_0007'])
    archive = tmp_path/'sync.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as file:
        for path in sorted(root.rglob('*')):
            file.write(path, 'sync/'+path.relative_to(root).as_posix())
    from_dir = prepare_sync(root, mat, split, list_path=listing)
    from_zip = prepare_sync(archive, mat, split, list_path=listing)
    assert from_zip == from_dir and from_zip['info']['frames'] == 2
    folder = NYUSyncDataset(root, from_dir['samples'], (28, 42), full_target=True)
    zipped = NYUSyncDataset(archive, from_zip['samples'], (28, 42), full_target=True)
    assert zipped.files.prefix == 'sync/'
    for index in range(len(folder)):
        for key in ('image', 'depth', 'valid'):
            torch.testing.assert_close(zipped[index][key], folder[index][key], rtol=0, atol=0)
    assert pickle.loads(pickle.dumps(zipped))[1]['image'].shape == (3, 28, 42)
    batches = list(torch.utils.data.DataLoader(zipped, batch_size=1, num_workers=2))
    assert sorted(b['index'].item() for b in batches) == [0, 1]
    (tmp_path/'list.txt').write_text('/absent_0001a/rgb_00000.jpg /absent_0001a/sync_depth_00000.png 518.8579\n')
    with pytest.raises(FileNotFoundError):
        prepare_sync(archive, mat, split, list_path=listing)


def test_dav2_finetune_trains_dpt_at_finetune_lr(tmp_path, nyu_fixture):
    mat, _, split = nyu_fixture
    _, state, spec = dav2_checkpoint(tmp_path)
    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=False,
                     epochs=1, batch_size=1, accumulate=1, workers=0, height=28, width=42,
                     lr=1.61e-4, head_lr=1.61e-4, finetune_lr=3.22e-6, weight_decay=.01, resume=False,
                     augment=True, loss='silog', silog_lambda=.85, silog_sqrt=True, silog_batch=True,
                     train_target='full', lr_schedule='onecycle', clip_grad=.1, decoder='zoedepth',
                     evaluation='zoedepth', validate_every=1.)
    result = train_one(args, 'dav2', 42, split, mat, tmp_path/'runs', 'finetune', spec)
    run = json.loads((tmp_path/'runs/dav2-finetune-seed42/run.json').read_text())
    assert run['signature']['lr'] == {'head': 1.61e-4, 'backbone': 3.22e-6, 'dpt': 3.22e-6, 'bins': 1.61e-4}
    assert run['signature']['pretrained']['scope'] == 'depth_anything_v2'
    model = load_comparison_checkpoint(tmp_path/'runs/dav2-finetune-seed42/best.pt')
    moved = model.head.dpt.scratch.output_conv1.weight - state['depth_head.scratch.output_conv1.weight']
    assert 0 < moved.abs().max() < 1e-3    # pretrained DPT: small steps from the loaded weights
    assert result['architecture'] == 'dav2'
