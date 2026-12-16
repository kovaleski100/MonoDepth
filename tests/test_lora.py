from argparse import Namespace
from pathlib import Path
import json
import pytest
import torch
from pixel_depth.comparison.lora import LoRALinear, configure_lora
from pixel_depth.comparison.backbones import build_comparison_model, load_comparison_checkpoint
from pixel_depth.comparison.resources import make_optimizer, model_resources
from train import train_one
from pixel_depth.comparison.report import summarize
from pixel_depth.comparison.pretrained import source_metadata
from test_comparison import nyu_fixture


def test_lora_zero_delta_gradients_and_frozen_base():
    torch.manual_seed(6)
    layer=torch.nn.Linear(12,16)
    x=torch.randn(2,3,12)
    expected=layer(x).detach()
    original={k:v.clone() for k,v in layer.state_dict().items()}
    adapted=LoRALinear(layer,4,8)
    torch.testing.assert_close(adapted(x),expected,rtol=0,atol=0)
    opt=make_optimizer((p for p in adapted.parameters() if p.requires_grad),'adamw',.01,0.)
    for _ in range(3):
        opt.zero_grad();adapted(x).square().mean().backward();opt.step()
    assert adapted.lora_A.grad is not None and adapted.lora_B.grad.abs().sum()>0
    for key,value in adapted.base.state_dict().items():
        torch.testing.assert_close(value,original[key],rtol=0,atol=0)
    assert all(p.grad is None for p in adapted.base.parameters())


def test_8b_lora_memory_and_trainable_dtype():
    r=model_resources('pixel_depth',pixel_preset='pixelumm_8b',lora_rank=8,optimizer='adafactor')
    assert 6_000_000_000<r['frozen_parameters']<8_000_000_000
    assert 0<r['trainable_parameters']<100_000_000
    assert r['training_bytes_lower_bound']<16*1024**3
    model,_=build_comparison_model('pixel_depth','tiny',True)
    configure_lora(model,4,8)
    assert all(p.dtype==torch.float32 for p in model.parameters() if p.requires_grad)
    assert all(p.dtype==torch.bfloat16 for p in model.backbone.parameters() if not p.requires_grad)
    model(torch.randn(1,3,28,42))['depth'].mean().backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


def test_lora_finetune_shares_frozen_base_and_scratch_trains_in_full(tmp_path,nyu_fixture):
    mat,_,split=nyu_fixture
    base,_=build_comparison_model('pixel_depth','tiny')
    path=tmp_path/'base.pt';torch.save(base.backbone.state_dict(),path)
    source=source_metadata(dict(path=str(path),scope='backbone',source='synthetic fixture',pretraining_data='synthetic'))
    args=Namespace(device='cpu',amp='off',size='tiny',gradient_checkpointing=True,
        epochs=1,batch_size=1,accumulate=2,workers=0,height=28,width=42,lr=1e-4,
        finetune_lr=1e-5,lora_lr=2e-4,weight_decay=.01,resume=False,pixel_depth_preset='matched',
        optimizer='adamw',lora_rank=4,lora_alpha=8.)
    runs=tmp_path/'runs'
    scratch=train_one(args,'pixel_depth',42,split,mat,runs,'scratch')
    # A frozen random backbone is not a scratch baseline: LoRA never applies to scratch.
    assert scratch['adaptation']=='full' and scratch['trainable_parameters']==scratch['parameters']
    rows=[scratch]
    for seed in (42,43):
        row=train_one(args,'pixel_depth',seed,split,mat,runs,'finetune',source)
        assert row['adaptation']=='lora_and_decoder' and row['trainable_parameters']<row['parameters']
        rows.append(row)
        folder=runs/f'pixel_depth-finetune-seed{seed}'
        saved=torch.load(folder/'best.pt',weights_only=True)
        assert saved['signature']['lr']=={'head':1e-4,'lora':2e-4}
        assert saved['frozen_base'].startswith('../frozen-bases/')
        assert not any('.base.weight' in key for key in saved['model'])
        restored=load_comparison_checkpoint(folder/'best.pt')
        assert restored(torch.zeros(1,3,28,42))['depth'].shape==(1,1,28,42)
        assert any(isinstance(m,LoRALinear) for m in restored.modules())
        args.resume=True
        assert train_one(args,'pixel_depth',seed,split,mat,runs,'finetune',source)==row
        args.resume=False
    # Both seeds reference one immutable frozen base.
    assert len(list((runs/'frozen-bases').iterdir()))==1
    report=summarize(rows[:2],tmp_path)
    assert len(report['finetune_vs_scratch'])==1
    # The whole runs tree is portable; its original pretrained source is not needed.
    import shutil
    moved=tmp_path/'moved-runs'
    shutil.move(str(runs),moved)
    path.unlink()
    restored=load_comparison_checkpoint(moved/'pixel_depth-finetune-seed43'/'best.pt')
    assert restored(torch.zeros(1,3,28,42))['depth'].shape==(1,1,28,42)


@pytest.mark.parametrize('architecture',['dinov2','pixel_depth'])
def test_probe_freezes_backbone_and_trains_only_decoder(tmp_path,nyu_fixture,architecture):
    mat,_,split=nyu_fixture
    torch.manual_seed(7)
    model,_=build_comparison_model(architecture,'tiny')
    target=model.backbone.encoder if architecture=='dinov2' else model.backbone
    path=tmp_path/'source.pt';torch.save(target.state_dict(),path)
    source=source_metadata(dict(path=str(path),scope='encoder' if architecture=='dinov2' else 'backbone',
        source='synthetic fixture',pretraining_data='synthetic'))
    args=Namespace(device='cpu',amp='off',size='tiny',gradient_checkpointing=False,
        epochs=1,batch_size=1,accumulate=2,workers=0,height=28,width=42,lr=1e-4,head_lr=3e-4,
        weight_decay=.01,resume=False,pixel_depth_preset='matched',optimizer='adamw')
    row=train_one(args,architecture,42,split,mat,tmp_path/'runs','probe',source)
    assert row['adaptation']=='decoder_only' and 0<row['trainable_parameters']<row['parameters']
    folder=tmp_path/'runs'/f'{architecture}-probe-seed42'
    saved=torch.load(folder/'best.pt',weights_only=True)
    assert saved['signature']['lr']=={'head':3e-4}
    assert all(key.startswith('head.') or not key.endswith(('weight','bias')) for key in saved['model'])
    restored=load_comparison_checkpoint(folder/'best.pt')
    for key,value in target.state_dict().items():
        prefix='backbone.encoder.' if architecture=='dinov2' else 'backbone.'
        torch.testing.assert_close(restored.state_dict()[prefix+key].float(),value.float(),rtol=0,atol=0)


def test_official_und_weights_load_before_lora_with_bf16_backbone(tmp_path):
    from test_pretrained_comparison import small_official_adapter
    from pixel_depth.comparison.pixelumm import pixelumm_key_map
    from pixel_depth.comparison.pretrained import apply_pretrained
    model=small_official_adapter()
    model.backbone.to(torch.bfloat16)
    mapping=pixelumm_key_map(model.backbone)
    state={original:torch.randn_like(model.backbone.state_dict()[key].float())*.02
           for key,original in mapping.items()}
    path=tmp_path/'official-schema.pt';torch.save(state,path)
    spec=source_metadata(dict(path=str(path),scope='pixelumm_und',source='synthetic official-schema fixture',pretraining_data='synthetic'))
    apply_pretrained(model,'pixel_depth',spec)
    expected=model.backbone.layers[0].self_attn.q_proj.weight.detach().clone()
    configure_lora(model,4,8.)
    pred=model(torch.randn(1,3,32,48))['depth']
    pred.mean().backward()
    torch.testing.assert_close(model.backbone.layers[0].self_attn.q_proj.base.weight,expected,rtol=0,atol=0)
    assert model.backbone.layers[0].self_attn.q_proj.base.weight.grad is None
    assert model.backbone.layers[0].self_attn.q_proj.lora_B.grad.abs().sum()>0
