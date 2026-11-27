# Vessel Label Generation (UniVessel-label)

English | [中文](README.zh-CN.md)

Modality-aware vessel-mask and bifurcation-label generation for **UniVessel**
(*Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis*,
MICCAI 2026).

## Overview

UniVessel-label produces modality-specific vessel masks and bifurcation
coordinates from procedurally simulated vessel networks. Starting from an
initial vessel graph simulated with an L-system and Murray's law, the pipeline
renders curved, collision-aware vessels, controls the diameter distribution and
field of view for the target modality, and emits:

- a vessel **mask** (binary `.tif`),
- **bifurcation coordinates** (`.txt`, pixel coordinates),
- a warped second view plus the ground-truth **affine matrix** used to
  supervise registration.

The generated image–label pairs can supervise segmentation, registration and
bifurcation-detection tasks in a zero-shot manner.

## Pipelines

Two entry points are provided.

**`pipeline.py`: vessel masks only.** For each iteration it runs `main.py` to
simulate a vessel graph, renders it with `vis.py`, then binarises the result,
resizes it to `--target_size` (2048 by default) and restricts it to the
circular field of view, as in the registration pipeline. Output is saved as
`mask_data_gen/mask_idx_n.tif`.

**`pipeline_registration.py`: paired data for registration.** For each
iteration it runs:

1. **`main.py`**: simulate a vessel graph (`retina_cco.am`) with RetinaSim
   (L-system + Murray's law).
2. **`vis.py`**: render the graph into a vessel mask and extract bifurcation
   coordinates. Vessels are drawn as splines with collision-aware layout;
   diameter distribution, tortuosity, branch suppression near the optic disc,
   and field of view are all tunable.
3. **`affine_augmentor.py`**: apply one random affine transform (rotation,
   scaling, translation, shear) to create a warped second view, and save the
   2×3 ground-truth matrix.
4. **`cirmask.py`**: restrict both views to the modality-specific circular
   field of view and discard bifurcation pairs that fall outside it.

Custom scripts in this release: `pipeline.py`, `pipeline_registration.py`,
`vis.py`, `affine_augmentor.py`, `cirmask.py`. The remaining Python modules
(`main.py`, `lsystem.py`, `vascular.py`, `pymira/`, `lsystemlib/`, …) are the
RetinaSim library this work builds upon.

## Installation

### Python

```bash
pip install -r requirements.txt
```

The custom pipeline additionally requires `opencv-python`, `matplotlib` and
`scipy`.

### RetinaGen (.NET)

Vessel simulation in `main.py` calls **RetinaGen**, a C#/.NET component
(sources in `RetinaGen/`). It requires the **.NET 6.0 SDK**. Build it, then
point `config.py` at the build output, either by editing the file or via
environment variables:

```bash
export RETINAGEN_DIR=/path/to/RetinaGen/bin/Release/net6.0
export RETINAGEN_DATA_DIR=/path/to/retinagen_data
```

See `README.RetinaSim.md` for the upstream RetinaSim installation notes
(including the optional Reanimate flow-simulation submodule, which is **not**
required here and is disabled by default).

## Usage

### Vessel masks

```bash
python pipeline.py --num_iterations 10 --cirmask_path sample_data/mask.png
```

### Registration data

```bash
python pipeline_registration.py --num_iterations 10 --cirmask_path sample_data/mask.png
```

Outputs are written to `registration_data_gen/`:

```
registration_data_gen/
├── masks_gen_raw_data/   # per-iteration folders idx_n/ with the .am graph and all files below
├── masks_gen/            # mask_idx_n_1.tif (original view), mask_idx_n_2.tif (warped view)
├── masks_txt_gen/        # mask_coordi_idx_n_{1,2}.txt, paired bifurcations (row i matches row i)
└── masks_gt/             # mask_gt_idx_n.txt, 2x3 affine matrix mapping view 1 to view 2
```

Key arguments (see `python pipeline_registration.py --help` for all):

| Argument | Default | Description |
| --- | --- | --- |
| `--num_iterations` | `200` | Number of label pairs to generate. |
| `--cirmask_path` | `sample_data/mask.png` | Circular field-of-view mask. |
| `--flip_threshold` | `99` | Iterations with index ≥ this are horizontally flipped; `0` disables. |
| `--target_size` | `2048` | Output mask resolution (square). |

The individual scripts can also be run standalone; each exposes its own
`--help`. The modality-specific appearance (FOV, vessel density, tortuosity,
diameter distribution) is controlled by the parameters passed to
`filter_and_generate(...)` and `plot(...)` at the bottom of `vis.py`.

## Sample data

`sample_data/mask.png` is the circular field-of-view mask from the
[FIRE](https://projects.ics.forth.gr/cvrl/fire/) dataset, used as the default
target field of view.

## Licensing

This module builds on **RetinaSim**, released under the **GNU AGPL v3.0**
(`LICENSE`). Accordingly, the code here is distributed under the same license.

## Acknowledgement

The vessel-graph simulation in this module is based on
[RetinaSim](https://github.com/simonwalkersamuel/retinasim). We thank the
authors for releasing their code:

> Brown, E.E., Guy, A.A., Holroyd, N.A. et al. Physics-informed deep generative
> learning for quantitative assessment of the retina. *Nat Commun* 15, 6859 (2024).
> https://doi.org/10.1038/s41467-024-50911-y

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
