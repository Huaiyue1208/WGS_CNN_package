# WGS–CNN Hologram Pipeline / WGS–CNN 全息图流水线

## English

### Overview

This repository implements the complete numerical path from random atom targets to phase-only SLM holograms:

1. Generate independent random physical tweezer coordinates and WGS focal-field labels.
2. Match randomly loaded atoms to a centered target with global squared-distance Hungarian assignment.
3. Train and physically verify a fully convolutional CNN using streamed HDF5 data.
4. Infer a selected matched trajectory and export one 8-bit grayscale BMP hologram per frame.

The implementation is extracted from the verified training notebook and the matching/data-generation code in `D:\xjy\project\v1`. It contains no plotting or notebook-only code.

### Default physical and array parameters

All values are editable in `config.yaml`.

| Parameter | Default |
|---|---:|
| Wavelength | 532 nm |
| Objective focal length | 12 mm |
| SLM pixel pitch | 17 µm |
| Gaussian beam radius | 4 mm = 235.294 SLM pixels |
| WGS propagation grid | 8192 × 8192 |
| CNN/SLM grid | 1024 × 1024 |
| Physical target extent | 2588 expanded-grid pixels |
| Nominal trap spacing | 6 µm = 16.362 CNN pixels |
| Random training grid | 128 × 128 |
| Random training atoms | 400 per frame |
| Matching source grid | 30 × 30 |
| Initially loaded atoms | 585 (65% of 900 sites) |
| Matching target | 20 × 20 |
| Moving atoms | 400 |
| Frames per trajectory | 21 |

The matching stage distinguishes the 585 initially loaded atoms from the 400 atoms selected to move. Unselected atoms remain stationary and are included in the continuous collision-clearance calculation.

### Installation

Python 3.11 or newer is recommended. Install a CUDA-enabled PyTorch build suitable for the local GPU, then install the remaining packages:

```bash
pip install -r requirements.txt
```

Full 8192-grid WGS generation is GPU- and storage-intensive. The default 5000-frame HDF5 file is approximately 84 GB. Generated data and outputs are excluded from Git.

### Configuration

`config.yaml` is the single source of user-editable settings. It contains:

- optical and hardware calibration;
- all atom counts, source/target grids, and trajectory frame counts;
- fixed WGS initialization and coordinate seeds;
- output paths and overwrite policy;
- training, CUDA, validation, and resume settings;
- loss definition and individual coefficients;
- trajectory file/index and physical evaluation settings.

Relative paths are interpreted from the directory containing `config.yaml`.

The default `loss.definition: local` is exactly

```text
L = 10 × (L_A,local + 0.001 × L_A,global)
    + 10 × L_phi,wrapped,local
    + 0.001 × L_phi,wrapped,global
```

The default local mask radii are 1, producing 3 × 3 neighborhoods, and the default raw unwrapped-phase coefficient is zero. All loss radii and coefficients are controlled only by `config.yaml`. The equation is implemented directly in `cnn_training.losses.focal_plane_loss()`; `train.py` passes `definition: local` to select its exact local branch. To select the global definition, set `definition: global`.

### Run the pipeline

Run commands from the repository root:

Run the complete pipeline with one command:

```bash
python main.py --config config.yaml
```

The default sequence is `dataset -> path -> train -> infer`. The inference
stage automatically uses the checkpoint produced by the training stage in the
same run. Add verification or run selected stages as needed:

```bash
python main.py --config config.yaml --stages dataset path train verify infer
python main.py --config config.yaml --stages path infer --trajectory-index 3
```

Existing dataset and trajectory files are reused. Pass
`--regenerate-existing` only when they should be regenerated. Individual
stage commands are also available:

```bash
python -m dataset_generation_wgs.generate_dataset --config config.yaml
python -m path_matching.generate_trajectories --config config.yaml
python -m cnn_training.train --config config.yaml
python -m cnn_training.verify --config config.yaml
python -m inference_slm.infer_and_export --config config.yaml --trajectory-index 0
```

The dataset generator writes `A_input`, `phi_input`, `A_label`, and `phi_label` as `(N,1,1024,1024)` float32 HDF5 arrays. It also stores the exact fixed phase and reproducibility metadata. Every sample starts from the same seed-2025 phase, and the first tweezer fixes the global phase gauge.

The canonical trajectory NPZ stores `(trajectory, frame, atom, xy)` physical WGS-grid coordinates plus assignments, atom IDs, stationary paths, seeds, path lengths, and collision metrics. Inference also accepts the verified notebook's legacy flattened PT format `(trajectory × frame, atom, xy)`.

Training writes `latest.pt`, `best_cnn.pt`, and `training_history.csv`. Verification writes per-frame and summary WGS/CNN physical metrics without figures.

Inference writes:

- `phi_slm_00.bmp` through `phi_slm_20.bmp`;
- `manifest.csv`;
- per-frame and summary physical metrics;
- per-transition and per-atom focal-phase changes.

SLM images use the exact verified mapping: wrap phase to `[-π,π]`, map linearly to `[0,255]`, clip, truncate to `uint8`, and save an unrotated/unflipped 1024 × 1024 grayscale BMP. No LUT, carrier grating, rotation, or flip is applied.

If the full HDF5 file is available, inference reads its stored fixed phase. Otherwise it reproduces the full seeded phase stream on the selected PyTorch device and crops its central 1024 × 1024 region.

### Tests

```bash
pytest -q
```

The tests cover configuration geometry, atom counts, physical sampling, the exact local loss formula, model tensor shapes, Hungarian endpoint behavior, and pixel-exact BMP quantization.

---

## 中文

### 项目简介

本仓库实现从随机原子目标到 SLM 相位全息图的完整流程：

1. 生成独立随机物理坐标，并使用 WGS 生成 CNN 训练标签。
2. 使用全局平方距离 Hungarian 算法，将随机装载原子匹配到中心目标阵列。
3. 使用流式 HDF5 数据训练全卷积 CNN，并进行无可视化的物理验证。
4. 对选定的匹配轨迹进行推理，为每一帧输出 8 位灰度 BMP 全息图。

代码来自已验证成功的训练 notebook 以及 `D:\xjy\project\v1` 中的数据生成和路径匹配实现。仓库不包含绘图、Notebook 显示或废弃调试代码。

### 默认物理参数与阵列规模

所有参数都可在 `config.yaml` 中修改。

| 参数 | 默认值 |
|---|---:|
| 波长 | 532 nm |
| 物镜焦距 | 12 mm |
| SLM 像素间距 | 17 µm |
| 高斯光束半径 | 4 mm，即 235.294 个 SLM 像素 |
| WGS 传播网格 | 8192 × 8192 |
| CNN/SLM 网格 | 1024 × 1024 |
| 物理目标范围 | 2588 个扩展网格像素 |
| 阱点间距 | 6 µm，即 16.362 个 CNN 像素 |
| 随机训练逻辑网格 | 128 × 128 |
| 每个训练帧的原子数 | 400 |
| 路径匹配源网格 | 30 × 30 |
| 初始装载原子数 | 585，即 900 个格点的 65% |
| 路径匹配目标阵列 | 20 × 20 |
| 移动原子数 | 400 |
| 每条轨迹帧数 | 21 |

路径匹配明确区分 585 个初始装载原子与其中 400 个移动原子。未被选中的原子保持静止，并参与连续轨迹碰撞距离计算。

### 安装

建议使用 Python 3.11 或更高版本。先按照本机 GPU 安装合适的 CUDA PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

完整 8192 网格 WGS 对 GPU 和磁盘要求很高。默认 5000 帧 HDF5 数据约为 84 GB，生成的数据和输出目录不会提交到 Git。

### 配置文件

`config.yaml` 是唯一需要修改的配置入口，包含：

- 光学和硬件参数；
- 原子数、源/目标网格及轨迹帧数；
- WGS 固定初相位和坐标随机种子；
- 输出路径及覆盖策略；
- 训练、CUDA、验证和断点续训设置；
- 损失函数选择与各项权重；
- 轨迹文件、轨迹编号和物理评估参数。

相对路径均以 `config.yaml` 所在目录为基准。

默认的 `loss.definition: local` 与成功 notebook 完全一致：

```text
L = 10 × (L_A,局部 + 0.001 × L_A,全局)
    + 10 × L_phi,局部环形相位
    + 0.001 × L_phi,全局环形相位
```

默认的两个局部掩膜半径均为 1，即使用 3 × 3 邻域；默认的未展开相位损失权重为 0。所有损失半径和权重仅由 `config.yaml` 控制。该公式直接写在 `cnn_training.losses.focal_plane_loss()` 中；`train.py` 通过传入 `definition: local` 选择完全一致的局部分支。若要使用全局损失，将 `definition` 设为 `global`。

### 运行流程

在仓库根目录执行：

使用一条命令运行完整流程：

```bash
python main.py --config config.yaml
```

默认顺序为 `dataset -> path -> train -> infer`。同一次运行中的推理阶段会
自动使用刚训练得到的 checkpoint。也可以加入验证阶段或仅运行指定阶段：

```bash
python main.py --config config.yaml --stages dataset path train verify infer
python main.py --config config.yaml --stages path infer --trajectory-index 3
```

程序默认复用已有的数据集和轨迹文件。只有需要重新生成时才使用
`--regenerate-existing`。各阶段仍可独立运行：

```bash
python -m dataset_generation_wgs.generate_dataset --config config.yaml
python -m path_matching.generate_trajectories --config config.yaml
python -m cnn_training.train --config config.yaml
python -m cnn_training.verify --config config.yaml
python -m inference_slm.infer_and_export --config config.yaml --trajectory-index 0
```

数据生成阶段写入 `A_input`、`phi_input`、`A_label` 和 `phi_label`，形状均为 `(N,1,1024,1024)`、类型为 float32，并保存固定初相位及可复现元数据。所有样本共享 seed 2025 的初相位，并以第一个阱点固定全局相位基准。

标准 NPZ 轨迹使用 `(轨迹, 帧, 原子, xy)` 结构保存扩展 WGS 网格上的物理坐标，并包含匹配关系、原子 ID、静止轨迹、随机种子、路径长度和碰撞指标。推理程序也兼容成功 notebook 使用的扁平 PT 格式。

训练阶段保存 `latest.pt`、`best_cnn.pt` 和 `training_history.csv`。验证阶段输出逐帧和汇总的 WGS/CNN 物理指标，不生成图片。

推理阶段输出 21 个 `phi_slm_XX.bmp` 文件、BMP 清单、逐帧与汇总物理指标，以及逐跳变和逐原子的焦平面相位变化 CSV。

BMP 严格采用成功 notebook 的硬件映射：相位包裹至 `[-π,π]`，线性映射到 `[0,255]`，裁剪后直接截断为 `uint8`，保存为未旋转、未翻转的 1024 × 1024 灰度 BMP。不额外应用 LUT、载波光栅、旋转或翻转。

如果完整 HDF5 数据存在，推理会读取其中保存的固定初相位；否则在所选 PyTorch 设备上重新生成完整的固定随机相位流，再截取中心 1024 × 1024 区域。

### 测试

```bash
pytest -q
```

测试覆盖配置和原子数、物理采样、与 notebook 完全一致的局部损失公式、模型张量形状、Hungarian 轨迹端点以及逐像素一致的 BMP 量化。

