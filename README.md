# Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis (UniVessel)

Code release for **UniVessel**:
*Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis*
(MICCAI 2026).

## Abstract

Precise analysis of ophthalmic diseases necessitates accurate vessel
segmentation, image registration, and bifurcation detection across multi-modal
images. However, automating these tasks is hindered by expensive manual
annotation, which is further exacerbated by various imaging modalities and
diseases. Existing generative methods for reducing labeling burden primarily
struggle with two challenges: (1) reliance on target-domain image-label pairs
and (2) difficulties in achieving a proper balance between controllability and
appearance realism. In addition, there is a lack of effective methods for
generating modality-dependent labels that can support multiple tasks. In this
paper, we propose a unified framework that first generates modality-specific
vessel masks and bifurcation labels, followed by the synthesis of realistic
target-modality images that are structurally consistent with the generated
labels, for zero-shot multi-modal and multi-task fundus image analysis.
Specifically, we first rely on vascular dynamics simulations to design a
flexible pipeline to synthesize labels. Then, by disentangling structure and
appearance via phase maps during the generation, we are able to generate
realistic images without requiring image-label pairs from target modalities.
Our framework is evaluated under four paradigms across three tasks, including
segmentation, registration, and keypoint detection, where our method achieves
strong zero-shot performance.

## Modules

UniVessel first generates modality-specific vessel masks and bifurcation labels,
then synthesises realistic target-modality images that are structurally
consistent with those labels, enabling zero-shot multi-modal, multi-task fundus
image analysis (segmentation, registration, bifurcation detection).

| Module | Description |
| --- | --- |
| [`phase_map_generation/`](phase_map_generation/README.md) | Local phase map computation. Phase maps act as the intermediate modality that disentangles structure from style during generation. Includes FIRE sample images and reference outputs. |
| [`UniVessel-label/`](UniVessel-label/README.md) | Modality-aware vessel-mask and bifurcation-label generation from procedurally simulated vessel networks, with affine-paired views for registration. |

Each module has its own English/中文 README and runnable sample data.

The code for UniVessel-img (diffusion-based image generation) is in preparation
and will be released soon.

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

Project: https://github.com/kaiwenli325/UniVessel
