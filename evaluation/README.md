# Sparse-VGGT evaluation

这个目录把当前仓库的 dense VGGT 和 Sparse-VGGT 放到同一套数据采样、模型输出和指标实现下。目标是比较 attention 改动前后的精度，而不是为每种方法各维护一份容易漂移的评测代码。

## 协议与开源来源

| 数据集 | 任务 | 默认协议/指标 | 主要开源来源 |
|---|---|---|---|
| CO3Dv2 | 10-view 相机位姿 | pairwise rotation/translation error，AUC@3/5/15/30；先按类别聚合，再求类别均值 | [VGGT evaluation branch](https://github.com/facebookresearch/vggt/tree/evaluation/evaluation) |
| RealEstate10K | 10-view 相机位姿 | Fast3R 发布的 `re10k_test_1800.txt`，scene-mean 与 global-pair AUC | [Fast3R](https://github.com/facebookresearch/fast3r/tree/33104d4b5b8df43795ecded236194958bbdac572) |
| 7Scenes | 多视图点云重建 | 每 20 帧取一帧；85% 高置信对应点做 Sim(3) 对齐；accuracy/completion/Chamfer/normal consistency | [Fast3R](https://github.com/facebookresearch/fast3r) / [Spann3R](https://github.com/HengyiWang/spann3r) |
| Neural RGB-D (NRGBD) | 多视图点云重建 | 每 40 帧取一帧；其余同上 | Fast3R / Spann3R |
| DTU | 多视图点云重建 | 每 5 帧取一帧；使用 Spann3R 发布的渲染深度和 binary mask | Fast3R / Spann3R |

实现固定参考版本：VGGT evaluation `4b8be14b574b58c91ecd699122daf3d8004901d4`、Fast3R `33104d4b5b8df43795ecded236194958bbdac572`、Spann3R `f89d6a23a8423d03f19c1c8248c3772831d742a5`、SimpleRecon `113b825084cc62166c6f5584d526650928127317`。本目录是面向 VGGT 输出格式的独立适配，不要求安装 Fast3R 或 Spann3R。

注意：官方 VGGT 只公开了 CO3Dv2 相机位姿代码。其余四套使用的是论文社区里最接近且已公开的 Fast3R/Spann3R 协议；因此论文报告时应明确写成“Fast3R/Spann3R protocol”，不要称为 VGGT 官方协议。

## 当前机器的数据状态

运行：

```bash
python -m evaluation.prepare status
```

截至本次布置：

- `/home/pzz/data/CO3Dv2_sample` 是 CO3Dv2 的 single-sequence subset 压缩包，不是 VGGT 官方 few-view 评测集。已有 84 个完成压缩包、8 个 `_in_progress` 文件。
- 已将完整的 `apple_000.zip` 和 `apple_001.zip` 解到 `/home/pzz/data/CO3Dv2`，可做端到端 smoke test。
- Apple smoke 使用 `set_lists_manyview_dev_1.json`，不能与 VGGT README 给出的官方 AUC 数字比较。
- RealEstate10K 的 Fast3R split 已固定在 `evaluation/splits/re10k_test_1800.txt`。文件名写 1800，公开文件实际有 1832 个唯一场景 ID。
- RealEstate10K 官方 metadata 已解压，测试集有 7711 个场景，1832 个 split ID 均可匹配；YouTube 像素帧尚未抽取。
- NRGBD 下载已验证可访问，但本次被源站/代理长时间限流，不能把未完成的 `.part` 当成数据集。
- 7Scenes、NRGBD 和 DTU 数据尚未完整落盘。

## 环境

当前可用环境是 `/home/pzz/miniforge3/envs/sparsevggt`。PyTorch 2.3.1 是 CUDA 12.1 build；这台机器需要把系统 CUDA 12.8 的 CUPTI 加到动态库路径：

```bash
conda activate /home/pzz/miniforge3/envs/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

python -m pip install -e .
python -m pip install -r evaluation/requirements.txt
```

`open3d` 只用于 normal consistency；未安装时 accuracy、completion 和 Chamfer 仍会计算，JSON 中会明确标记 normal metrics 未计算。`int8_fp16_sparse` / `int8_fp8_sparse` 还要求：

```bash
make install-kernels
```

## 数据准备

先复制并修改路径（本机文件已经生成，且被 Git 忽略）：

```bash
cp evaluation/configs/datasets.example.yaml evaluation/configs/datasets.local.yaml
python -m evaluation.prepare fetch-assets
```

### CO3Dv2

官方 pose 评测需要 full CO3Dv2 中的 `set_lists_fewview_dev.json`。当前 single-sequence subset 没有这个 split。使用 Meta 官方下载器时不要加 `--single_sequence_subset`：

```bash
cd /home/pzz/repos/co3d/co3d
python download_dataset.py \
  --download_folder /PATH/WITH/ENOUGH/SPACE/CO3Dv2 \
  --n_download_workers 4 \
  --n_extract_workers 4
```

完整数据准备好后：

```bash
cd /home/pzz/sparsevggt
python -m evaluation.preprocess_co3d \
  --co3d-root /PATH/TO/CO3Dv2 \
  --output /PATH/TO/CO3Dv2_vggt_annotations \
  --categories all
```

当前 apple 非官方 smoke annotation 的生成命令是：

```bash
python -m evaluation.preprocess_co3d \
  --co3d-root /home/pzz/data/CO3Dv2 \
  --output /home/pzz/data/CO3Dv2_vggt_annotations \
  --categories apple \
  --set-list-name set_lists_manyview_dev_1.json
```

### RealEstate10K

相机轨迹由 [Google RealEstate10K](https://google.github.io/realestate10k/download.html) 以 CC BY 4.0 发布。先下载约 720 MB 的 metadata：

```bash
python -m evaluation.prepare download-re10k-metadata \
  --output /home/pzz/data/RealEstate10K.tar.gz
tar -xzf /home/pzz/data/RealEstate10K.tar.gz -C /home/pzz/data
```

把 `datasets.local.yaml` 的 `metadata_test` 指向解压后的 `test/`。再用 `yt-dlp` + `ffmpeg` 只抽取 Fast3R split 中每个场景的 10 个确定性时间戳：

```bash
python -m evaluation.download_re10k_frames \
  --metadata-test /PATH/TO/RealEstate10K/test \
  --frames-test /home/pzz/data/RealEstate10K/frames/test \
  --split evaluation/splits/re10k_test_1800.txt \
  --num-frames 10 --seed 0
```

YouTube 视频可能已删除或受地区限制，脚本会续跑、跳过已有 JPG，并把失败场景写到 `evaluation/outputs/re10k_download.json`。

### 7Scenes

从 [Microsoft 7Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) 下载七个场景并解开场景内的 `seq-XX.zip`。数据仅允许 non-commercial use。然后按 SimpleRecon 的标定把 raw depth 投影到 RGB：

```bash
python -m evaluation.prepare_7scenes \
  --root /home/pzz/data/7scenes \
  --splits test
```

评测 loader 明确要求 `frame-XXXXXX.depth.proj.png`，不会静默回退到未配准 raw depth。

### Neural RGB-D

原始发布包可由脚本下载并解压：

```bash
python -m evaluation.prepare download-nrgbd
```

源站速度不稳定时，先用支持 HTTP Range 和断流续接的下载器获取完整 zip，再运行上面的解压命令：

```bash
python -m evaluation.range_download \
  https://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip \
  /home/pzz/data/neural_rgbd_data.zip \
  --connections 32 --retries 10
```

预期目录为 `scene/images/imgN.png`、`scene/depth/depthN.png`、`scene/poses.txt`。

### DTU

这里不是普通 DTU raw/MVSNet training 包，而是 Spann3R 提供的 evaluation 预处理版：每个 scan 需要 `images/`、`depths/*.npy`、`binary_masks/`、`cams/` 和 `pair.txt`。作者在 [Google Drive](https://drive.google.com/drive/folders/1bqtcVf8lK4VC8LgG-SIGRBECcrFqM7Wy) 发布了渲染深度和 mask；下载后把 `dtu.root` 指向该目录。没有这些 mask 时不要跑 DTU，否则协议不一致。该 MVSNet release 的 depth 和相机平移以毫米存储，loader 会统一转换为米。当前 RTX 4090 上 DTU 使用 `--dtype float32` 以避免 VGGT 某些 half checkpoint 卷积的 dtype 冲突。

## 运行评测

CO3Dv2 dense 与 sparse 使用相同的 seed 和每场景稳定采样：

```bash
python -m evaluation.evaluate_co3d \
  --attention dense --seed 0

python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend fp16_sparse \
  --sparse-ratio 0.5 \
  --seed 0
```

RealEstate10K：

```bash
python -m evaluation.evaluate_re10k --attention dense --seed 0
python -m evaluation.evaluate_re10k \
  --attention sparse --sparse-backend fp16_sparse --sparse-ratio 0.5 --seed 0
```

重建数据集：

```bash
python -m evaluation.evaluate_reconstruction --dataset seven_scenes --attention dense
python -m evaluation.evaluate_reconstruction --dataset nrgbd --attention dense
python -m evaluation.evaluate_reconstruction --dataset dtu --attention dense --dtype float32
```

把 `--attention dense` 换成以下参数即可比较 sparse：

```bash
--attention sparse --sparse-backend fp16_sparse --sparse-ratio 0.5
DTU sparse 同样建议加 `--dtype float32`。
```

调试时可加 `--max-scenes 1 --max-frames 10 --max-metric-points 200000`；论文正式结果不要设置 point cap。每处理完一个 scene 都会原子写 JSON，重建任务可用 `--resume` 续跑。

## 已验证的 smoke test

同一个 apple many-view dev 序列、相同 10 帧、VGGT-1B、BF16、RTX 4090：

| attention | AUC@30 | 单次 forward | peak allocated | mean layer sparsity |
|---|---:|---:|---:|---:|
| dense | 0.8452 | 704 ms | 6.76 GiB | - |
| FP16 sparse，目标 50% | 0.8237 | 1221 ms | 7.03 GiB | 49.50% |

输出位于 `evaluation/outputs/co3d_apple_manyview_smoke_*.json`（目录被 Git 忽略）。这是首次调用，Sparse 数字包含 Triton JIT/selector 开销，因此只能证明端到端可运行，不能作为最终 kernel latency 结论。性能对比应另做 warmup 和多次重复；精度评测则使用本目录固定的相同帧采样。

## 测试

```bash
python -m unittest evaluation.tests.test_metrics -v
```

单测覆盖 pairwise pose AUC 的基本不变量、translation sign ambiguity、Sim(3) 恢复和 depth unprojection。
