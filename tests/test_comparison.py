from argparse import Namespace
import json
from pathlib import Path
import h5py
import numpy as np
import pytest
from scipy.io import savemat
import torch
from pixel_depth import depth_loss
from pixel_depth.comparison.backbones import build_comparison_model, load_comparison_checkpoint
from train import train_one, main
from pixel_depth.comparison.report import summarize
from pixel_depth.data.nyu import NYUDataset, prepare_split, download


@pytest.fixture
def nyu_fixture(tmp_path):
    mat = tmp_path/'nyu.mat'
    count = 8
    with h5py.File(mat, 'w') as file:
        images = file.create_dataset('images', (count, 3, 640, 480), dtype='u1', chunks=(1,3,640,480), compression='gzip')
        depths = file.create_dataset('depths', (count,640,480), dtype='f4', chunks=(1,640,480), compression='gzip')
        scenes = file.create_dataset('scenes', (1,count), dtype=h5py.ref_dtype)
        for i in range(count):
            images[i] = np.full((3,640,480), 30+i*20, dtype='uint8')
            depths[i] = np.full((640,480), 1+i*.1, dtype='float32')
            name = f'room_{i//2}'
            cell = file.create_dataset(f'name{i}', data=np.array([ord(c) for c in name],dtype='uint16')[:,None])
            scenes[0,i] = cell.ref
    splits = tmp_path/'splits.mat'
    savemat(splits, {'trainNdxs': np.arange(1,5)[:,None], 'testNdxs': np.arange(5,9)[:,None]})
    split = prepare_split(mat, splits, tmp_path/'split.json', val_fraction=.5, strict_counts=False)
    return mat, splits, split


def test_shared_head_and_original_backbone_gradient():
    torch.manual_seed(42)
    baseline, _ = build_comparison_model('da3', 'tiny', True)
    torch.manual_seed(42)
    pixel, _ = build_comparison_model('pixel_depth', 'tiny', True)
    for key, value in baseline.head.state_dict().items():
        torch.testing.assert_close(value, pixel.head.state_dict()[key], rtol=0, atol=0)
    for model in (baseline,pixel):
        out = model(torch.randn(1,3,28,42))
        depth_loss(out, torch.ones(1,1,28,42)).backward()
        assert all(p.grad is not None for p in model.backbone.parameters() if p.requires_grad)


def test_mat_orientation_scene_split_and_original_resolution(nyu_fixture):
    mat, _, split = nyu_fixture
    assert len(split['train']) == len(split['val']) == 2
    assert len(split['test']) == 4
    assert not set(split['train']) & set(split['val'])
    assert {i//2 for i in split['train']}.isdisjoint({i//2 for i in split['val']})
    train = NYUDataset(mat,split['train'],(28,42),True)[0]
    test = NYUDataset(mat,split['test'],(28,42))[0]
    assert train['image'].shape == (3,28,42)
    assert train['depth'].shape == (1,28,42)
    assert test['depth'].shape == (1,480,640)
    assert test['valid'].sum() == (471-45)*(601-41)


def test_two_trainings_summary_resume_and_load(tmp_path,nyu_fixture):
    mat, _, split = nyu_fixture
    args = Namespace(device='cpu',amp='off',size='tiny',gradient_checkpointing=True,
                     epochs=1,batch_size=1,accumulate=2,workers=0,height=28,width=42,
                     lr=1e-4,weight_decay=.01,resume=False)
    root=tmp_path/'runs'
    rows=[train_one(args,arch,42,split,mat,root) for arch in ('da3','pixel_depth')]
    summary=summarize(rows,tmp_path)
    assert rows[0]['optimizer_steps']==rows[1]['optimizer_steps']==1
    assert 'pixel_depth_abs_rel_improvement_percent' in summary
    model=load_comparison_checkpoint(root/'da3-seed42/best.pt')
    assert model(torch.zeros(1,3,28,42))['depth'].shape==(1,1,28,42)
    args.resume=True
    assert train_one(args,'da3',42,split,mat,root)==rows[0]
    # Exercise restoring full optimizer/RNG and evaluating from a finished last.pt.
    (root/'da3-seed42/test.json').unlink()
    restored=train_one(args,'da3',42,split,mat,root)
    assert restored['raw_abs_rel']==rows[0]['raw_abs_rel']


def test_download_resumes_or_restarts_without_corruption(tmp_path,monkeypatch):
    import io
    from pixel_depth.data import nyu
    data=b'valid dataset bytes'
    target=tmp_path/'download.mat'
    target.with_suffix('.mat.part').write_bytes(data[:5])
    class Response(io.BytesIO):
        status=200  # Server ignores Range: full payload must replace partial data.
        headers={'Content-Length': str(len(data))}
    monkeypatch.setattr(nyu,'urlopen',lambda *a,**k: Response(data))
    download('https://example.test/data',target,len(data))
    assert target.read_bytes()==data
    assert not target.with_suffix('.mat.part').exists()


def test_dry_run_does_not_create_workdir(tmp_path):
    root=tmp_path/'not-created'
    main(['--work-dir',str(root),'--device','cpu','--dry-run'])
    assert not root.exists()


def test_interrupted_training_resumes_same_weights(tmp_path,nyu_fixture,monkeypatch):
    import train as compare
    mat, _, split=nyu_fixture
    args=Namespace(device='cpu',amp='off',size='tiny',gradient_checkpointing=False,
                   epochs=2,batch_size=1,accumulate=2,workers=0,height=28,width=42,
                   lr=1e-4,weight_decay=.01,resume=False)
    uninterrupted=tmp_path/'uninterrupted'
    interrupted=tmp_path/'interrupted'
    compare.train_one(args,'da3',42,split,mat,uninterrupted)
    evaluate_original=compare.evaluate
    calls=0
    def fail_second_validation(*a,**k):
        nonlocal calls
        calls+=1
        if calls==2:
            raise RuntimeError('Simulated interruption')
        return evaluate_original(*a,**k)
    monkeypatch.setattr(compare,'evaluate',fail_second_validation)
    with pytest.raises(RuntimeError,match='Simulated'):
        compare.train_one(args,'da3',42,split,mat,interrupted)
    monkeypatch.setattr(compare,'evaluate',evaluate_original)
    args.resume=True
    compare.train_one(args,'da3',42,split,mat,interrupted)
    a=torch.load(uninterrupted/'da3-seed42/last.pt',weights_only=True)
    b=torch.load(interrupted/'da3-seed42/last.pt',weights_only=True)
    assert a['steps']==b['steps']==2
    for key,value in a['model'].items():
        torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)


def test_visual_gallery_uses_same_test_samples_and_shared_scales(tmp_path, nyu_fixture):
    from PIL import Image
    from pixel_depth.comparison.run_files import atomic_save
    from pixel_depth.comparison.gallery import export_visual_comparison
    mat, _, split = nyu_fixture
    root=tmp_path/'runs'
    for seed in (42,43):
        for arch in ('da3','pixel_depth'):
            torch.manual_seed(seed)
            model,_=build_comparison_model(arch,'tiny')
            path=root/f'{arch}-seed{seed}'/'best.pt'
            path.parent.mkdir(parents=True)
            signature={'seed':seed,'architecture':arch,'size':'tiny','image_size':[28,42],
                       'split':split,'protocol':'nyuv2-monocular-scratch-v1','amp':'off'}
            atomic_save({'format':'pixel-depth-comparison-v1','signature':signature,
                         'model':model.state_dict(),'epoch':1},path)
    gallery=tmp_path/'visuals'
    manifest=export_visual_comparison(mat,split,root,gallery,[42,43],count=2)
    assert len(manifest['examples'])==4
    assert [r['sample_index'] for r in manifest['examples'][:2]]==[r['sample_index'] for r in manifest['examples'][2:]]
    assert set(manifest['test_indices']) <= set(split['test'])
    assert manifest['depth_color_range_m']==[0,10]
    assert manifest['error_color_range_m']==[0,2]
    for row in manifest['examples']:
        with Image.open(gallery/row['image']) as img:
            assert img.size==(2560,1044)
    assert (gallery/'index.html').exists()
    assert len(json.loads((gallery/'manifest.json').read_text())['examples'])==4
    assert export_visual_comparison(mat,split,root,gallery,[42],count=0) is None


def test_three_seeds_summary_has_sample_standard_deviation(tmp_path):
    rows=[]
    for seed,a,b in ((42,.29,.30),(43,.31,.28),(44,.30,.29)):
        for arch,value in (('da3',a),('pixel_depth',b)):
            rows.append(dict(architecture=arch,seed=seed,raw_abs_rel=value,raw_rmse=1.,
                             raw_delta1=.5,median_aligned_abs_rel=.2,parameters=10,
                             training_seconds=2.,peak_cuda_allocated_bytes=0))
    report=summarize(rows,tmp_path)
    assert report['seeds']==[42,43,44]
    assert report['da3']['raw_abs_rel']['mean']==pytest.approx(.30)
    assert report['da3']['raw_abs_rel']['std']==pytest.approx(.01)
    assert len(report['paired_abs_rel_improvement'])==3
    assert (tmp_path/'comparison.md').exists()


def test_silog_sqrt_matches_zoedepth_form():
    torch.manual_seed(0)
    pred, target = torch.rand(1,1,6,8)+.5, torch.rand(1,1,6,8)+.5
    g = pred.log()-target.log()
    zoedepth = 10*torch.sqrt(g.var(unbiased=False)+.15*g.mean()**2)
    value = depth_loss({'depth': pred}, target, scale_invariant_weight=.85, sqrt=True)
    torch.testing.assert_close(value, zoedepth)
    plain = depth_loss({'depth': pred}, target)
    torch.testing.assert_close(plain, g.square().mean()-.5*g.mean()**2)


def test_augment_moves_image_depth_and_mask_together():
    from pixel_depth.data.nyu import augment
    torch.manual_seed(1)
    depth = torch.linspace(1, 5, 640).expand(480, 640).clone()
    image = (depth/5).expand(3, 480, 640).clone()
    mask = torch.ones(480, 640, dtype=torch.bool)
    flips = 0
    for _ in range(20):
        a_image, a_depth, a_mask = augment(image, depth, mask, degrees=0.)
        flipped = a_depth[0, 0] > a_depth[0, -1]
        flips += int(flipped)
        torch.testing.assert_close(a_depth, depth.flip(-1) if flipped else depth)
        assert a_mask.all() and a_image.min() >= 0 and a_image.max() <= 1
    assert 0 < flips < 20
    _, r_depth, r_mask = augment(image, depth, mask, degrees=30.)
    assert not r_mask.all() and (r_depth[r_mask] > 0).all() and (r_depth[~r_mask] == 0).all()


def test_recipe_keeps_old_signatures_and_records_changes(nyu_fixture):
    from pixel_depth.comparison.settings import run_signature
    _, _, split = nyu_fixture
    base = dict(size='tiny', height=28, width=42, epochs=1, batch_size=1, accumulate=2,
                lr=1e-4, weight_decay=.01, amp='off', gradient_checkpointing=False)
    old = run_signature(Namespace(**base), 'da3', 42, split)
    defaults = run_signature(Namespace(**base, augment=False, loss='silog', silog_lambda=.5,
                                       silog_sqrt=False, lr_schedule='cosine', clip_grad=1.), 'da3', 42, split)
    assert old == defaults
    changed = run_signature(Namespace(**base, augment=True, loss='silog', silog_lambda=.85,
                                      silog_sqrt=True, lr_schedule='onecycle', clip_grad=.1), 'da3', 42, split)
    assert {k: changed[k] for k in ('augment', 'silog_lambda', 'silog_sqrt', 'clip_grad')} == \
        {'augment': True, 'silog_lambda': .85, 'silog_sqrt': True, 'clip_grad': .1}
    assert 'OneCycle' in changed['schedule'] and 'loss' not in changed


def test_zoedepth_recipe_trains_and_resumes(tmp_path, nyu_fixture):
    mat, _, split = nyu_fixture
    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=False,
                     epochs=2, batch_size=1, accumulate=2, workers=0, height=28, width=42,
                     lr=1e-4, weight_decay=.01, resume=False, augment=True, loss='silog',
                     silog_lambda=.85, silog_sqrt=True, lr_schedule='onecycle', clip_grad=.1)
    root = tmp_path/'runs'
    first = train_one(args, 'da3', 42, split, mat, root)
    assert first['optimizer_steps'] == 2
    lrs = [json.loads(line)['next_lr']['head'] for line in (root/'da3-seed42/metrics.jsonl').read_text().splitlines()]
    assert lrs[-1] < lrs[0] <= 1e-4
    args.resume = True
    (root/'da3-seed42/test.json').unlink()
    assert train_one(args, 'da3', 42, split, mat, root)['raw_abs_rel'] == first['raw_abs_rel']
    args.resume, args.augment = True, False
    with pytest.raises(ValueError, match='Configuration differs'):
        train_one(args, 'da3', 42, split, mat, root)


def test_berhu_loss_option_trains(tmp_path, nyu_fixture):
    mat, _, split = nyu_fixture
    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=False,
                     epochs=1, batch_size=1, accumulate=2, workers=0, height=28, width=42,
                     lr=1e-4, weight_decay=.01, resume=False, loss='berhu')
    result = train_one(args, 'da3', 42, split, mat, tmp_path/'runs')
    assert result['optimizer_steps'] == 1
    assert json.loads((tmp_path/'runs/da3-seed42/run.json').read_text())['signature']['loss'] == 'berhu'


def test_zoedepth_head_shapes_groups_and_shared_init():
    from train import parameter_groups
    from pixel_depth.comparison.settings import run_setup
    heads = []
    for arch in ('dinov2', 'pixel_depth'):
        torch.manual_seed(7)
        model, cfg = build_comparison_model(arch, 'tiny', decoder='zoedepth')
        out = model(torch.rand(2, 3, 56, 70))['depth']
        assert out.shape == (2, 1, 56, 70) and (out > 0).all()
        heads.append({k: v for k, v in model.state_dict().items() if k.startswith('head.bins.')})
    for key, value in heads[0].items():
        torch.testing.assert_close(value, heads[1][key], rtol=0, atol=0)
    args = Namespace(lr=1e-4, head_lr=2e-4, finetune_lr=1e-5, decoder='zoedepth')
    lr = run_setup(args, 'dinov2', 'finetune')['lr']
    assert lr == {'head': 2e-4, 'backbone': 1e-5, 'bins': 2e-4}
    names = {group['name']: group['lr'] for group in parameter_groups(model, {**lr, 'backbone': 1e-5})}
    assert names == {'backbone': 1e-5, 'head': 2e-4, 'bins': 2e-4}
    assert build_comparison_model('dinov2', 'small', decoder='zoedepth')[1]['out_layers'] == (2, 5, 8, 11)


def test_silog_batch_pools_pixels_of_all_images():
    pred = torch.tensor([[[[1., 2.]]], [[[1., 4.]]]])
    target = torch.ones_like(pred)
    g = pred.log().flatten()
    pooled = depth_loss({'depth': pred}, target, scale_invariant_weight=.85, per_image=False)
    torch.testing.assert_close(pooled, g.square().mean()-.85*g.mean()**2)


def test_full_zoedepth_pipeline_trains_validates_mid_epoch_and_reloads(tmp_path, nyu_fixture):
    mat, _, split = nyu_fixture
    args = Namespace(device='cpu', amp='off', size='tiny', gradient_checkpointing=False,
                     epochs=2, batch_size=1, accumulate=1, workers=0, height=28, width=42,
                     lr=1e-4, weight_decay=.01, resume=False, augment=True, loss='silog',
                     silog_lambda=.85, silog_sqrt=True, silog_batch=True, train_target='full',
                     lr_schedule='onecycle', clip_grad=.1, decoder='zoedepth', evaluation='zoedepth',
                     validate_every=.5)
    root = tmp_path/'runs'
    result = train_one(args, 'dinov2', 42, split, mat, root)
    rows = [json.loads(line) for line in (root/'dinov2-seed42/metrics.jsonl').read_text().splitlines()]
    assert [row['epoch'] for row in rows] == [.5, 1, 1.5, 2]
    assert result['best_epoch'] in (.5, 1, 1.5, 2) and result['optimizer_steps'] == 4
    signature = json.loads((root/'dinov2-seed42/run.json').read_text())['signature']
    assert signature['decoder'] == 'zoedepth' and signature['evaluation'] == 'zoedepth'
    assert signature['lr']['bins'] == 1e-4
    model = load_comparison_checkpoint(root/'dinov2-seed42/best.pt')
    assert type(model.head).__name__ == 'ZoeDepthHead'
    from test import test_run
    (root/'dinov2-seed42/test.json').unlink()
    assert test_run(root/'dinov2-seed42', mat, split, 'cpu')['raw_abs_rel'] == pytest.approx(result['raw_abs_rel'])
