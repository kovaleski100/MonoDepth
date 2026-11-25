#!/usr/bin/env python3
"""One real PixelUMM UND step, with optional LoRA for a local 24 GB GPU."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from pixel_depth.comparison_models import build_comparison_model
from pixel_depth.losses import depth_loss
from pixel_depth.pretraining import apply_pretrained
from pixel_depth.resources import make_optimizer, model_resources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--lora-rank',type=int,default=0)
    p.add_argument('--lora-alpha',type=float,default=16.)
    p.add_argument('--optimizer',choices=('adamw','adafactor'),default='adamw',help='Must match the training run')
    args=p.parse_args()
    if args.lora_rank<0 or args.lora_alpha<=0:p.error('Invalid LoRA rank/alpha')
    if not torch.cuda.is_available():p.error('An allocated CUDA GPU is required')
    if not torch.cuda.is_bf16_supported():p.error('bf16 CUDA support is required')
    expected=model_resources('pixel_depth',pixel_preset='pixelumm_8b',optimizer=args.optimizer,lora_rank=args.lora_rank,lora_alpha=args.lora_alpha)
    available,total=torch.cuda.mem_get_info()
    if available<expected['training_bytes_lower_bound']+4*1024**3:
        p.error('Insufficient free GPU memory for the 8B validation step')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():p.error('Output report already exists; use another path')
    report={'status':'running','scientific_benchmark':False,'optimizer_steps':0,
        'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
        'gpu_total_bytes':total,'initial_gpu_free_bytes':available,'resources':expected,
        'source':'nvidia/PixelUMM@4bb3ce9a112e7e1c7d375b1c5bd64f54d259ecc8/S8-F22-R05'}
    started=time.perf_counter()
    try:
        torch.manual_seed(42)
        model,cfg=build_comparison_model('pixel_depth','small',True,pixel_preset='pixelumm_8b',
            backbone_dtype=torch.bfloat16 if args.lora_rank else None)
        report['transfer']=apply_pretrained(model,'pixel_depth',dict(scope='pixelumm_und',
            path=str(args.checkpoint),source=report['source'],pretraining_data='official PixelUMM Stage 2 corpus'))
        if args.lora_rank:
            from pixel_depth.lora import configure_lora
            report['lora']=configure_lora(model,args.lora_rank,args.lora_alpha)
        model.to('cuda').train()
        gc.collect()
        optimizer=make_optimizer((p for p in model.parameters() if p.requires_grad),args.optimizer,1e-4,.01)
        image=torch.randn(1,3,224,294,device='cuda')
        target=torch.ones(1,1,224,294,device='cuda')*2
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(image)
            loss=depth_loss(pred,target)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        report.update(status='passed',optimizer_steps=1,loss=float(loss.detach()),
            gradient_norm_before_clip=float(norm),output_shape=list(pred['depth'].shape),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-started
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
