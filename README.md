# 左右手运动想象脑电解码 · 109 人队列

使用 PhysioNet EEGMMIDB v1.0.0 的全部 109 名受试者。每人取第 4、8、12 轮左右手运动想象，共 327 份 EDF。使用相同的 CSP＋LDA，在相同测试试次上比较同一人换一轮与换一个人时的表现。

[实验报告](REPORT.md) · [109 人逐人结果](results/participant_scores.csv) · [逐试次预测](results/trial_predictions.csv)

![单人复现与 109 人配对得分](results/decoding_results.png)

## 复现

使用 Python 3.12。打开解压后的项目目录。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe run_analysis.py
```

**macOS 或 Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python run_analysis.py
```

首次运行下载约 0.85 GB 的原始 EDF，缓存在 `data/`。已有缓存可用 `--data-dir` 指定。结果写入 `results/`，可用 `--output-dir` 改位置。`--jobs` 控制并行数，默认 2，内存有限时可设为 1。也可从项目根目录打开 `analysis.ipynb` 运行。

分析保留原始事件编号。S088、S092 和 S100 的记录使用多相重采样统一到 160 Hz。两种验证分别产生 327 个留一轮折和 109 个留一人折。所有折各自拟合 CSP 和 LDA。 [采样率说明](https://moabb.neurotechx.com/docs/generated/moabb.datasets.PhysionetMI.html)

## 输出文件

| 路径 | 内容 |
| --- | --- |
| `analysis.ipynb` | 运行分析并查看人群指标和逐人得分 |
| `run_analysis.py` | 读取、重采样、滤波、切段、分组训练、评分和制图 |
| `test_analysis.py` | 事件对齐、留出划分和评分测试 |
| `results/data_manifest.csv` | 每份 EDF 的 SHA-256、原始采样率、分析采样率、数据秩和试次计数 |
| `results/trial_predictions.csv` | 所有试次的标签及两种验证的留出预测 |
| `results/fold_scores.csv` | 436 个训练测试折的样本量和分数 |
| `results/run_scores.csv` | 同一批测试试次上的逐轮配对分数 |
| `results/participant_scores.csv` | 109 人的三轮均值与配对差 |
| `results/summary.json` | 实验设置、总体得分、混淆矩阵、软件版本 |
| `results/decoding_results.png` | S001 三轮分数和 109 人配对散点图 |

CSV 中的 `event_sample` 是原始 EDF 的采样点索引，可结合清单中的 `original_sampling_hz` 换算为秒。分数和差值用 0–1 比例单位。混淆矩阵的行是真值、列是预测，顺序均为左手、右手。

## 数据来源

Schalk G. *EEG Motor Movement/Imagery Dataset*, v1.0.0, PhysioNet，ODC Attribution 1.0。原始 EDF 在复现时从数据源获取。 [PhysioNet 数据与引用信息](https://physionet.org/content/eegmmidb/1.0.0/) · [数据 DOI](https://doi.org/10.13026/C28G6P)
