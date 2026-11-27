# 血管标签生成 (UniVessel-label)

[English](README.md) | 中文

**UniVessel** 的模态感知血管 mask 与分叉点标签生成模块
（*Cross-domain Controllable Generation Enables Zero-shot Fundus Image
Analysis*，MICCAI 2026）。

## 简介

UniVessel-label 从程序化模拟的血管网络出发，生成符合特定模态特性的血管 mask 与
分叉点坐标。流程先用 L-system 与 Murray 定律模拟初始血管图，再渲染出自然弯曲、
避免碰撞的血管，并按目标模态控制管径分布与视野，最终输出：

- 血管 **mask**（二值 `.tif`）；
- **分叉点坐标**（`.txt`，像素坐标）；
- 一个仿射变换后的第二视图，以及用于监督配准的**真值仿射矩阵**。

生成的图像–标签对可用于零样本的分割、配准与分叉点检测任务。

## 流程

提供两个入口脚本。

**`pipeline.py`：只生成血管 mask。** 每次迭代运行 `main.py` 模拟血管图，用
`vis.py` 渲染，然后与配准流程一样做二值化、缩放到 `--target_size`（默认
2048）并套用 cirmask，结果保存为 `mask_data_gen/mask_idx_n.tif`。

**`pipeline_registration.py`：生成配准用的配对数据。** 每次迭代依次运行：

1. **`main.py`**：使用 RetinaSim（L-system + Murray 定律）模拟血管图
   （`retina_cco.am`）。
2. **`vis.py`**：将血管图渲染为 mask并提取分叉点坐标。血管以样条曲线绘制并进行
   碰撞规避；管径分布、弯曲度、视盘附近分叉抑制以及视野范围均可调。
3. **`affine_augmentor.py`**：施加一次随机仿射变换（旋转、缩放、平移、剪切）
   得到第二视图，并保存 2×3 真值矩阵。
4. **`cirmask.py`**：将两个视图限制在模态特定的圆形视野内，并剔除落在视野外的
   分叉点对。

本次开源的自定义脚本：`pipeline.py`、`pipeline_registration.py`、`vis.py`、
`affine_augmentor.py`、`cirmask.py`。其余 Python 模块（`main.py`、`lsystem.py`、
`vascular.py`、`pymira/`、`lsystemlib/` 等）为本工作所依赖的 RetinaSim 库。

## 安装

### Python

```bash
pip install -r requirements.txt
```

自定义流程还需 `opencv-python`、`matplotlib` 与 `scipy`。

### RetinaGen (.NET)

`main.py` 中的血管模拟会调用 **RetinaGen**（C#/.NET 组件，源码位于 `RetinaGen/`），
需要 **.NET 6.0 SDK**。编译后，通过编辑 `config.py` 或设置环境变量将其指向编译
输出：

```bash
export RETINAGEN_DIR=/path/to/RetinaGen/bin/Release/net6.0
export RETINAGEN_DATA_DIR=/path/to/retinagen_data
```

上游 RetinaSim 的安装说明见 `README.RetinaSim.md`（含可选的 Reanimate 血流模拟
子模块，本模块**不需要**，且默认关闭）。

## 使用

### 血管 mask

```bash
python pipeline.py --num_iterations 10 --cirmask_path sample_data/mask.png
```

### 配准数据

```bash
python pipeline_registration.py --num_iterations 10 --cirmask_path sample_data/mask.png
```

输出写入 `registration_data_gen/`：

```
registration_data_gen/
├── masks_gen_raw_data/   # 每次迭代一个 idx_n/ 子文件夹，含 .am 血管图及下列所有文件
├── masks_gen/            # mask_idx_n_1.tif（原始视图）、mask_idx_n_2.tif（变换后视图）
├── masks_txt_gen/        # mask_coordi_idx_n_{1,2}.txt，配对分叉点（第 i 行一一对应）
└── masks_gt/             # mask_gt_idx_n.txt，视图 1 到视图 2 的 2x3 仿射矩阵
```

主要参数（完整列表见 `python pipeline_registration.py --help`）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--num_iterations` | `200` | 生成的标签对数量。 |
| `--cirmask_path` | `sample_data/mask.png` | 圆形视野 cirmask。 |
| `--flip_threshold` | `99` | 迭代序号 ≥ 此值时做水平翻转；设为 `0` 关闭。 |
| `--target_size` | `2048` | 输出 mask 分辨率（正方形）。 |

各脚本也可单独运行，均提供 `--help`。模态特定的外观（视野、血管密度、弯曲度、
管径分布）由 `vis.py` 末尾传入 `filter_and_generate(...)` 和 `plot(...)` 的参数
控制。

## 示例数据

`sample_data/mask.png` 为
[FIRE](https://projects.ics.forth.gr/cvrl/fire/) 数据集的圆形视野 cirmask，作为默认
的目标视野。

## 许可

本模块基于 **RetinaSim** 开发，后者以 **GNU AGPL v3.0** 发布（见 `LICENSE`）。
因此本模块代码同样遵循该许可。

## 致谢

本模块的血管图生成参考了
[RetinaSim](https://github.com/simonwalkersamuel/retinasim)，感谢作者开源代码：

> Brown, E.E., Guy, A.A., Holroyd, N.A. et al. Physics-informed deep generative
> learning for quantitative assessment of the retina. *Nat Commun* 15, 6859 (2024).
> https://doi.org/10.1038/s41467-024-50911-y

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
