# Phase Map Generation

English | [中文](README.zh-CN.md)

Local phase map computation for **UniVessel**
(*Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis*, MICCAI 2026).

## Overview

UniVessel uses local phase maps as an intermediate modality that bridges
structure and style during image generation. A phase map encodes structural
features such as edges and lines while suppressing device- and
modality-dependent intensity and contrast variations. This module computes
such maps from fundus images.

For each input image, the local phase is obtained from the monogenic-signal
phase congruency (`phasepack.phasecongmono`), normalised from `[-pi/2, pi/2]`
to `[0, 255]`, optionally restricted to a circular field of view, and saved as
an 8-bit `*_phase.tif` image.

## Installation

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `opencv-python`, `phasepack`.

## Usage

```bash
python gen_phase_maps.py \
    --image_dir sample_data/images \
    --output_dir sample_data/outputs \
    --mask sample_data/mask.png
```

Arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `--image_dir` | `sample_data/images` | Directory of input images. |
| `--output_dir` | `sample_data/outputs` | Directory for the generated phase maps. |
| `--mask` | `sample_data/mask.png` | Circular field-of-view mask. Pass `""` to disable masking. |
| `--suffix` | `_phase` | Suffix appended to each output file name. |

The mask is automatically resized to match each image when their sizes differ.

## Sample data

`sample_data/` contains four images from the
[FIRE](https://projects.ics.forth.gr/cvrl/fire/) retinal registration dataset
together with the circular field-of-view `mask.png`. Running the command above
reproduces the reference phase maps provided in `sample_data/outputs/`.

```
sample_data/
├── images/          # FIRE sample images
├── mask.png         # circular field-of-view mask
└── outputs/         # reference phase maps (*_phase.tif)
```

## Citation

If you find this code useful, please cite:

```bibtex
@InProceedings{LiKai_Crossdomain_MICCAI2026,
        author = { Li, Kaiwen AND He, Hangzhou AND Hu, Jiakui AND Yao, Zhengjian AND Zeng, Shuang AND Fu, Ourui AND Zhu, Lei AND Lu, Yanye},
        title = { { Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis } },
        booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
        year = {2026},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 16881},
        month = {September},
        page = {pending}
}
```
