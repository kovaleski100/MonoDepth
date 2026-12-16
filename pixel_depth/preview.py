# SPDX-License-Identifier: Apache-2.0
"""Training previews: a PNG with RGB | GT | prediction | error, every 5% of the epochs.

Each board starts with a color legend (depth and error scales, black = no measurement).

Shared by the Pixel-Depth CLI (``pixel-depth train``) and the comparison (train.py).
The samples are fixed (the first ones of the validation set), so consecutive
previews show the same scenes and the evolution of the model is visible.
Depth is shown in raw metric scale, without median alignment.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

_ANCHORS = np.array([[0, 0, 4], [66, 10, 104], [147, 38, 103], [221, 81, 58],
                     [252, 165, 10], [252, 255, 164]], dtype=float)


def _palette(anchors, values, valid, maximum):
    """Piecewise-linear colormap through ``anchors`` on the fixed range [0, maximum]; invalid pixels black."""
    position = np.clip(np.nan_to_num(values, nan=0., posinf=maximum, neginf=0.)/maximum, 0., 1.)*(len(anchors)-1)
    index = np.minimum(position.astype(int), len(anchors)-2)
    rgb = anchors[index]*(1-(position-index))[..., None] + anchors[index+1]*(position-index)[..., None]
    rgb[~valid] = 0
    return Image.fromarray(rgb.astype('uint8'))


def depth_colors(values, valid, maximum):
    """Depth: magma-like, dark (near) to light yellow (far); invalid pixels black."""
    return _palette(_ANCHORS, values, valid, maximum)


# Error: white (no error) to dark red, a different palette so it is not read as depth.
_ERROR_ANCHORS = np.array([[255, 255, 255], [252, 187, 161], [251, 106, 74],
                           [203, 24, 29], [103, 0, 13]], dtype=float)


def error_colors(values, valid, maximum):
    """Absolute error: white = 0 m, dark red = ``maximum`` or more; invalid pixels black."""
    return _palette(_ERROR_ANCHORS, values, valid, maximum)


def _font(size):
    """Pillow's default font at ``size`` (Pillow >= 10.1); the small bitmap font otherwise."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def scale_bar(width, maximum, ticks, title, low, high, height=86, colors=depth_colors):
    """Color legend: title, gradient 0..``maximum`` with tick values in meters, and what each end means."""
    bar = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(bar)
    small, label = _font(12), _font(13)
    draw.text((8, 2), title, fill='black', font=label)
    left, right, top, bottom = 8, width-24, 22, 44
    gradient = np.tile(np.linspace(0, maximum, right-left, dtype='float32'), (bottom-top, 1))
    bar.paste(colors(gradient, np.ones_like(gradient, dtype=bool), maximum), (left, top))
    draw.rectangle((left-1, top-1, right, bottom), outline='black')
    for tick in ticks:
        x = left + round((right-left-1)*tick/maximum)
        draw.line((x, bottom, x, bottom+4), fill='black')
        text = f'{tick:g}' + (' m' if tick == ticks[0] else '') + ('+' if tick == maximum and tick == ticks[-1] else '')
        draw.text((x - draw.textlength(text, font=small)//2 if tick else x, bottom+5), text, fill='black', font=small)
    draw.text((left, bottom+22), low, fill='black', font=small)
    draw.text((right - draw.textlength(high, font=small), bottom+22), high, fill='black', font=small)
    return bar


def color_legend(width, max_depth=10., max_error=2.):
    """Legend strip for the boards: depth scale, error scale, and what black means."""
    half = width // 2
    strip = Image.new('RGB', (width, 112), 'white')
    strip.paste(scale_bar(half, max_depth, _ticks(max_depth), 'Profundidade (GT e Predicao), em metros',
                          'escuro = perto da camera', 'claro = longe'), (0, 0))
    strip.paste(scale_bar(width-half, max_error, _ticks(max_error),
                          '|erro| = |Predicao - GT|, em metros (acima do maximo fica igual ao maximo)',
                          'branco = diferenca perto de 0 m', 'vermelho escuro = diferenca grande',
                          colors=error_colors), (half, 0))
    ImageDraw.Draw(strip).text(
        (8, 92), 'Preto no GT e no |erro| = pixel sem medida do sensor (bordas, buracos), '
        'ignorado nas metricas. A predicao existe em todos os pixels.', fill='black', font=_font(12))
    return strip


def _ticks(maximum, count=5):
    """About ``count`` round tick values from 0 to ``maximum``."""
    step = maximum / count
    magnitude = 10 ** math.floor(math.log10(step))
    step = min((m*magnitude for m in (1, 2, 2.5, 5, 10) if m*magnitude >= step), default=step)
    return [round(i*step, 6) for i in range(int(maximum/step + 1e-9) + 1)]


def preview_epochs(epochs, fraction=.05):
    """1-based epochs that get a preview: every ``fraction`` of the run, plus the last one."""
    every = max(1, round(epochs*fraction))
    return set(range(every, epochs+1, every)) | {epochs}


def _first_view(tensor, spatial_dims):
    """[..., H, W] (or [..., C, H, W] with spatial_dims=3) -> first view only."""
    return tensor.reshape(-1, *tensor.shape[-spatial_dims:])[0]


def _display_rgb(image, size):
    """Normalized image [C,H,W] -> uint8 RGB at ``size``; per-image min-max, whatever the normalization."""
    image = F.interpolate(image[None, :3].float(), size, mode='bilinear', align_corners=False)[0]
    image = (image - image.min()) / (image.max() - image.min()).clamp_min(1e-6)
    return (image.permute(1, 2, 0).cpu().numpy()*255).astype('uint8')


@torch.no_grad()
def save_preview(model, samples, path, title, device, amp=None, cameras=False,
                 max_depth=10., max_error=2., panel_width=320):
    """Predict ``samples`` (dataset items) and save one preview board to ``path``.

    Returns the mean raw AbsRel over the shown samples (only an indication: the
    validation metric reported per epoch is the one that counts).
    """
    was_training = model.training
    model.eval()
    rows, scores = [], []
    try:
        for sample in samples:
            image = sample['image'][None].to(device)
            kwargs = {k: sample[k][None].to(device) for k in ('extrinsics', 'intrinsics')} if cameras else {}
            with torch.autocast(torch.device(device).type, enabled=amp is not None, dtype=amp):
                prediction = model(image, **kwargs)['depth'].float()
            target = _first_view(sample['depth'], 2).float()
            valid = _first_view(sample['valid'], 2).bool() if 'valid' in sample else torch.ones_like(target, dtype=torch.bool)
            valid &= torch.isfinite(target) & (target > 0)
            prediction = F.interpolate(_first_view(prediction, 2)[None, None], target.shape,
                                       mode='bilinear', align_corners=False)[0, 0].cpu()
            h, w = target.shape
            size = (max(1, round(h*panel_width/w)), panel_width)
            pred, gt, mask = prediction.numpy(), target.numpy(), valid.numpy()
            if mask.any():
                scores.append(float((np.abs(pred[mask]-gt[mask])/gt[mask]).mean()))
            panels = [Image.fromarray(_display_rgb(_first_view(sample['image'], 3), size)),
                      depth_colors(gt, mask, max_depth),
                      depth_colors(pred, np.ones_like(mask), max_depth),
                      error_colors(np.abs(pred-gt), mask, max_error)]
            rows.append([p.resize(size[::-1], Image.NEAREST) for p in panels])
    finally:
        model.train(was_training)
    ph, pw = rows[0][0].height, rows[0][0].width
    legend = color_legend(4*pw, max_depth, max_error)
    header, caption = 22 + legend.height, 18
    board = Image.new('RGB', (4*pw, header + len(rows)*(caption+ph)), 'white')
    draw = ImageDraw.Draw(board)
    draw.text((6, 5), title, fill='black')
    board.paste(legend, (0, 20))
    names = ('RGB', f'GT (0-{max_depth:g} m)', f'Predicao (0-{max_depth:g} m)', f'|erro| (0-{max_error:g} m)')
    for r, row in enumerate(rows):
        y = header + r*(caption+ph)
        for c, panel in enumerate(row):
            draw.text((c*pw+6, y+3), names[c], fill='black')
            board.paste(panel, (c*pw, y+caption))
    path.parent.mkdir(parents=True, exist_ok=True)
    board.save(path)
    return sum(scores)/len(scores) if scores else math.nan
