# 相位图生成

[English](README.md) | 中文

**UniVessel** 的局部相位图计算模块
（*Cross-domain Controllable Generation Enables Zero-shot Fundus Image Analysis*，MICCAI 2026）。

## 简介

UniVessel 使用局部相位图作为连接结构与风格的中间模态。相位图编码边缘、线条等
结构特征，同时抑制与设备、模态相关的强度和对比度差异。本模块从眼底图像计算
相位图。

对每张输入图像，使用单演信号相位一致性（`phasepack.phasecongmono`）得到局部
相位，将其从 `[-pi/2, pi/2]` 归一化到 `[0, 255]`，可选地限制在圆形视野范围内，
最后保存为 8 位的 `*_phase.tif` 图像。

## 安装

```bash
pip install -r requirements.txt
```

依赖：`numpy`、`opencv-python`、`phasepack`。

## 使用

```bash
python gen_phase_maps.py \
    --image_dir sample_data/images \
    --output_dir sample_data/outputs \
    --mask sample_data/mask.png
```

参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--image_dir` | `sample_data/images` | 输入图像目录。 |
| `--output_dir` | `sample_data/outputs` | 相位图输出目录。 |
| `--mask` | `sample_data/mask.png` | 圆形视野 cirmask，传入 `""` 可关闭 cirmask。 |
| `--suffix` | `_phase` | 追加到输出文件名的后缀。 |

当 cirmask 与图像尺寸不一致时，会自动将 cirmask 缩放到图像尺寸。

## 示例数据

`sample_data/` 包含来自
[FIRE](https://projects.ics.forth.gr/cvrl/fire/) 视网膜配准数据集的四张图像，
以及圆形视野 cirmask `mask.png`。运行上述命令即可复现 `sample_data/outputs/` 中提供
的参考相位图。

```
sample_data/
├── images/          # FIRE 示例图像
├── mask.png         # 圆形视野 cirmask
└── outputs/         # 参考相位图 (*_phase.tif)
```

## 引用

如果本代码对您有帮助，请引用：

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
