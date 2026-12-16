# SPDX-License-Identifier: Apache-2.0
"""NYUv2 raw training frames of the BTS/ZoeDepth/Depth Anything NYU pipeline.

ZoeDepth (and Depth Anything V1/V2, Table 4a) train on 24,231 frames of the raw
NYUv2 sequences, aligned to RGB by BTS ("sync"), listed in
``nyudepthv2_train_files_with_gt.txt``. The list is copied verbatim from
LiheYoung/Depth-Anything@1d03336771fe09c5398ffdd211441e33941a97dc
(metric_depth/train_test_inputs/, from ZoeDepth, MIT), SHA-256 below.

Here only the TRAINING images change; validation and test stay the labeled sets
of split.json, so labeled and sync runs are evaluated on exactly the same images.
Frames are dropped when their scene is a validation or a test scene: raw folders
are scene parts (kitchen_0028a, kitchen_0028b, ...) of the labeled scene names
(kitchen_0028). The official list does contain one test scene, bookstore_0001
(1,383 frames, 11 of the 654 test images); ZoeDepth trains on it, we do not.

Sample decoding follows ZoeDepth's DataLoadPreprocess for NYU: RGB JPEG / 255,
16-bit PNG depth in millimetres / 1000, valid = 1e-3 < depth < 10, no crop
(avoid_boundary False, as in config.py), so unlike the labeled MAT the
evaluation crop is not applied to the training mask (sync borders have zero depth).

The frames are read from the scene folder or straight from BTS's sync.zip (scenes under
sync/ in the archive). Reading the zip avoids extracting ~73k small files: on the NFS
share each file creation costs ~0.2 s, so the extraction alone takes hours.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import zipfile

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .nyu import _scene_names, model_sample

SYNC_LIST = Path(__file__).with_name('nyudepthv2_train_files_with_gt.txt')
SYNC_LIST_SHA256 = '66e2beb718a58c5c946c169f6e70cc6ae166ddd19f5618266fff52ff7443e0e9'
SYNC_LIST_FRAMES = 24231


def base_scene(folder):
    """Raw scene part -> labeled scene name: 'kitchen_0028b' -> 'kitchen_0028'."""
    return re.sub(r'(?<=\d)[a-z]$', '', folder)


def read_sync_list(path=SYNC_LIST, verify=True):
    data = Path(path).read_bytes()
    if verify and hashlib.sha256(data).hexdigest() != SYNC_LIST_SHA256:
        raise ValueError(f'Unexpected sync list checksum: {path}')
    samples = []
    for line in data.decode().splitlines():
        if line.strip():
            rgb, depth = line.split()[:2]
            samples.append((rgb.lstrip('/'), depth.lstrip('/')))
    if verify and len(samples) != SYNC_LIST_FRAMES:
        raise ValueError('Unexpected number of frames in the sync list')
    return samples


class SyncFiles:
    """Sync frames by list path ('kitchen_0028b/rgb_00045.jpg'), from the scene folder
    or from sync.zip. `probe` is a listed path used to find the scene folder inside the
    zip. Each process (DataLoader worker) opens its own handle on the zip."""

    def __init__(self, path, probe):
        self.path = Path(path).expanduser().resolve()
        self.is_zip = self.path.is_file()
        self.prefix, self.names = '', None
        self._zip = self._pid = None
        if self.is_zip:
            if not zipfile.is_zipfile(self.path):
                raise ValueError(f'Not a folder nor a zip archive: {self.path}')
            names = self._archive().namelist()
            match = next((name for name in names if name == probe or name.endswith('/'+probe)), None)
            if match is None:
                raise FileNotFoundError(f'{probe} not found in {self.path}; see scripts/data/baixar_nyu_sync.sh')
            self.prefix = match[:len(match)-len(probe)]
            self.names = {name[len(self.prefix):] for name in names if name.startswith(self.prefix)}

    def _archive(self):
        if self._pid != os.getpid():
            self._zip, self._pid = zipfile.ZipFile(self.path), os.getpid()
        return self._zip

    def exists(self, relative):
        return relative in self.names if self.is_zip else (self.path/relative).is_file()

    def open(self, relative):
        """A path or an in-memory file that PIL's Image.open accepts."""
        if not self.is_zip:
            return self.path/relative
        return io.BytesIO(self._archive().read(self.prefix+relative))

    def __getstate__(self):   # the zip handle is not shared with (spawned) workers
        return {**self.__dict__, '_zip': None, '_pid': None}


def prepare_sync(sync_dir, labeled, split, output=None, list_path=SYNC_LIST, check_files=True):
    """Training frames of the sync list without the validation and test scenes of
    `split`. Returns {'samples': [(rgb, depth), ...], 'info': {...}} and, with
    `output`, writes it as JSON (the info goes into each run signature)."""
    samples = read_sync_list(list_path, verify=Path(list_path) == SYNC_LIST)
    with h5py.File(labeled, 'r') as file:
        scenes = _scene_names(file, file['images'].shape[0])
    held_out = {'val': {scenes[i] for i in split['val']}, 'test': {scenes[i] for i in split['test']}}
    kept, excluded = [], {'val': {}, 'test': {}}
    for rgb, depth in samples:
        scene = base_scene(rgb.split('/')[0])
        where = next((name for name, names in held_out.items() if scene in names), None)
        if where:
            excluded[where][scene] = excluded[where].get(scene, 0) + 1
        else:
            kept.append((rgb, depth))
    if not kept:
        raise ValueError('No sync training frame left after removing validation/test scenes')
    if check_files:
        files = SyncFiles(sync_dir, kept[0][0])
        absent = [path for pair in kept for path in pair if not files.exists(path)]
        if absent:
            raise FileNotFoundError(f'{len(absent)} sync files missing under {files.path}, e.g. {absent[:3]}; '
                                    'see scripts/data/baixar_nyu_sync.sh')
    digest = hashlib.sha256(json.dumps(kept).encode()).hexdigest()
    info = {'list': 'ZoeDepth nyudepthv2_train_files_with_gt.txt', 'list_sha256': SYNC_LIST_SHA256,
            'listed_frames': len(samples), 'frames': len(kept), 'frames_sha256': digest,
            'excluded_frames': {name: sum(counts.values()) for name, counts in excluded.items()},
            'excluded_scenes': {name: dict(sorted(counts.items())) for name, counts in excluded.items()}}
    result = {'samples': kept, 'info': info}
    if output is not None:
        Path(output).write_text(json.dumps({'info': info, 'samples': kept})+'\n')
    return result


class NYUSyncDataset(Dataset):
    """Raw sync frames for TRAINING (validation/test use NYUDataset). `sync_dir` is the
    scene folder or sync.zip."""

    def __init__(self, sync_dir, samples, image_size=(392, 518), augment=False, full_target=False):
        self.samples = [tuple(pair) for pair in samples]
        self.files = SyncFiles(sync_dir, self.samples[0][0])
        self.sync_dir = self.files.path
        self.image_size = tuple(image_size)
        self.augment = augment
        self.full_target = full_target

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image
        rgb, depth_path = self.samples[index]
        with Image.open(self.files.open(rgb)) as file:
            image = np.asarray(file.convert('RGB'), dtype=np.float32) / 255.
        with Image.open(self.files.open(depth_path)) as file:
            depth = np.asarray(file, dtype=np.float32) / 1000.   # 16-bit PNG, millimetres
        if image.shape != (480, 640, 3) or depth.shape != (480, 640):
            raise ValueError(f'Unexpected sync frame size: {rgb} {image.shape}, {depth_path} {depth.shape}')
        image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        depth = torch.from_numpy(depth)
        mask = (depth > 1e-3) & (depth < 10.)
        return {**model_sample(image, depth, mask, self.image_size, True, self.augment, self.full_target),
                'index': index}
