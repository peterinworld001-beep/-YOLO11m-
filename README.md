# -YOLO11m-
基于YOLO11m的夜间监控异常入侵检测系统初级实现，可在本系统上进一步优化训练提高准确率
# 夜间监控异常入侵检测系统 — YOLO11m + ExDark

基于 ExDark 数据集，使用 YOLO11m 实现的低光照目标检测系统，附带 Gradio Web 界面，支持图片上传和实时摄像头检测，自动识别入侵行为并触发警报。

支持 12 类目标：`Bicycle` `Boat` `Bottle` `Bus` `Car` `Cat` `Chair` `Cup` `Dog` `Motorbike` `People` `Table`

## 环境要求

- Python 3.11
- PyTorch 2.5.1+ (CUDA 12.1)
- Ultralytics 8.3.0+

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Web 界面

```bash
python app.py
```

打开 `http://localhost:7860` 即可使用。

### 3. 训练模型

```bash
python train.py
```

### 4. 断点续训

```bash
python resume.py         # 从 last.pt 继续
python resume.py best    # 从 best.pt 继续
```

### 5. 推理演示

```bash
python detect_demo.py
```

## 项目结构

```
project-code/
├── datasets/ExDark/           # ExDark 数据集 (YOLO 格式)
│   ├── images/train/          # 训练图片 (5890张)
│   ├── images/val/            # 验证图片 (1472张)
│   ├── labels/train/          # 训练标注
│   ├── labels/val/            # 验证标注
│   └── exdark.yaml            # 数据集配置
├── annotations_raw/           # 原始标注文件 (ExDark_Annno)
├── app.py                     # Gradio Web 界面（主应用）
├── train.py                   # 训练脚本
├── resume.py                  # 断点续训脚本
├── detect_demo.py             # 推理演示脚本
├── requirements.txt           # 依赖
├── yolo11m.pt                 # 预训练权重
└── README.md                  # 项目说明
```

## 结果

训练完成后的输出保存在 `runs/train/exdark_yolo11m/`:

| 文件 | 说明 |
|------|------|
| `weights/best.pt` | 最佳模型 (39MB) |
| `weights/last.pt` | 最后 epoch 模型 (39MB) |
| `results.csv` | 训练指标 (145 epochs) |
| `confusion_matrix.png` | 混淆矩阵 |

## Web 界面功能

- 图片上传检测 & 摄像头实时检测
- 置信度阈值可调
- 异常目标（人、车等）自动告警 + 截图存档
- 检测日志实时显示