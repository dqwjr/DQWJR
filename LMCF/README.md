# YOLOv8s 改进版：MAD-Conv + PCD-SPPF + BPRF + LTDA-Head

面向**小目标 / 弱纹理**检测（如传感器编号、字符、工业零件刻印）的 YOLOv8s 改进实现。

四个模块分别作用于 **下采样（主干）→ 多尺度上下文（主干末端）→ 特征融合（颈部）→ 检测头**，
在不显著增加参数量的前提下提升小目标的定位与识别精度。

| 位置 | 模块 | 作用 | 文件 |
|---|---|---|---|
| 主干下采样 | **MAD-Conv** | 最大-平均差异的细节增强下采样 | `MAD-Conv.py` |
| 主干末端 | **PCD-SPPF** | 渐进式空洞卷积的多尺度上下文建模 | `PCD-SPPF.py` |
| 颈部融合 | **BPRF** | 门控双先验残差融合（替代直接 Concat） | `BPRF.py` |
| 检测头 | **LTDA-Head** | 轻量化解耦检测头 | `LTDA-Head.py` |

> 模型结构配置见 `yolov8s-improved.yaml`（检测尺度 P2 / P3 / P4）。

---

## 目录结构

```
.
├── yolov8s-improved.yaml   # 网络结构配置（Backbone + Neck + Head）
├── MAD-Conv.py             # 局部细节增强下采样卷积
├── PCD-SPPF.py             # 多尺度上下文建模
├── BPRF.py                 # 深浅层特征融合
├── LTDA-Head.py            # 轻量化解耦检测头
├── registry.py             # 把 4 个模块注册进 Ultralytics（关键）
├── train.py                # 训练
├── val.py                  # 验证 / 测试
├── predict.py              # 推理
├── data.yaml               # 数据集配置示例（按自己的数据改）
├── requirements.txt        # 运行环境
└── README.md
```

---

## 一、网络结构

`yolov8s-improved.yaml` 把 YOLOv8s 的下采样卷积、SPPF、颈部 Concat、检测头整体替换：

```
Backbone
  P1/2   Conv 3x3 s2
  P2/4   MADConv  -> C2f x3
  P3/8   MADConv  -> C2f x6
  P4/16  MADConv  -> C2f x6
  P5/32  MADConv  -> C2f x3 -> PCD-SPPF

Neck（top-down + bottom-up，融合处全部用 BPRF）
  P5 -> up -> BPRF(P4)  -> C2f  -> P4
  P4 -> up -> BPRF(P3)  -> C2f  -> P3
  P3 -> up -> BPRF(P2)  -> C2f  -> P2
  P2 -> down -> BPRF(P3) -> C2f -> P3
  P3 -> down -> BPRF(P4) -> C2f -> P4

Head
  LTDA-Head 接 P2 / P3 / P4 三个尺度
```

YOLOv8s 原始结构参数量约 11.2 M，本结构约 **9.1 M**（检测头轻量化后整体反而更小）。

---

## 二、四个模块

### 1. MAD-Conv（`MAD-Conv.py`）

```
F    = CBS1x1(X)
D    = MaxPool3x3(F) - AvgPool3x3(F)     # 局部显著差异
Y    = CBS3x3,s2(F + D)                  # 残差补偿后下采样
```

最大池化保留边缘/笔画等强响应，平均池化给出局部基线，两者之差即"细节先验"。
把它加回特征再下采样，可缓解小目标在 1/2 下采样时被平滑掉的问题。
**不引入额外可学习参数**（只多了两次池化）。

### 2. PCD-SPPF（`PCD-SPPF.py`）

```
F  = CBS1x1(X)
F1 = DWCBS(d=1)(F);  F2 = DWCBS(d=2)(F1);  F3 = DWCBS(d=3)(F2)
Y  = CBS1x1(Concat(F, F1, F2-F1, F3-F2))
```

用空洞率 1/2/3 的深度卷积逐级扩大感受野，并把**相邻尺度的上下文差异**显式建模，
比 SPPF 的池化堆叠更保留弱纹理与细结构。

### 3. BPRF（`BPRF.py`）

```
Ps = DWCBS(fd');  Pd = DWCBS(fl')
G  = Sigmoid(Conv1x1(Concat(Ps, Pd)))    # 逐像素空间门控
P  = G*Ps + (1-G)*Pd
Y  = CBS1x1(Fm + DWCBS3x3(Fm)),  Fm = fd' + fl' + P
```

不再"拼起来就完事"，而是让网络自己决定**每个位置更信语义还是更信细节**。
该模块是**双输入**，在 YAML 中写成 `[[-1, 6], 1, BPRF, [512]]`。

### 4. LTDA-Head（`LTDA-Head.py`）

```
X -> CBS1x1
     ├─ 分类：DWCBS3x3 ∥ DWCBS5x5 -> Concat -> CBS1x1 -> Conv1x1 -> Cls
     └─ 回归：DWCBS3x3 -> DWCBS3x3 -> Conv1x1 -> Reg
```

分类/回归完全解耦，全部分支使用深度可分离卷积；分类分支并联 3×3 与 5×5 两种感受野，
兼顾字符笔画细节与编号整体结构。继承 Ultralytics 的 `Detect`，复用其解码与损失。

---

## 三、环境

```bash
pip install -r requirements.txt
```

- Python 3.11、PyTorch 2.2.1、Ultralytics 8.4.x（其余版本请先跑 `python registry.py` 自检）
- 单卡 8 GB 显存可跑 `imgsz=640, batch=8`（P2 尺度较吃显存，先 `batch=4` 试）

---

## 四、数据集

按 YOLO 格式组织：

```
datasets/sensor/
├── images/
│   ├── train/  *.jpg
│   └── val/    *.jpg
└── labels/
    ├── train/  *.txt      # 每行: cls cx cy w h（归一化）
    └── val/    *.txt
```

`data.yaml`：

```yaml
path: datasets/sensor
train: images/train
val: images/val

names:
  0: sensor_id
```

> `train.py` 会自动读取 `nc` 并写入模型配置，**不需要手动改 yaml 里的 nc**。

---

## 五、使用

```bash
# 训练（默认读 data.yaml，200 轮）
python train.py

# 指定参数
python train.py --data data.yaml --epochs 200 --batch 8 --imgsz 640 --device 0

# 推理时加载预训练权重（形状不匹配的层会自动跳过）
python train.py --weights yolov8s.pt

# 验证 / 测试集评估
python val.py --weights runs/yolov8s_improved/weights/best.pt --split val

# 推理
python predict.py --source imgs/ --conf 0.25 --save-txt

# 断点续训
python train.py --resume runs/yolov8s_improved/weights/last.pt
```

---

## 六、自定义模块是怎么接进 Ultralytics 的

Ultralytics **没有开放模块注册接口**，YAML 里的模块名必须满足两个条件：

1. 能在 `ultralytics.nn.tasks` 的全局命名空间里被 `globals()[name]` 找到；
2. `parse_model` 能推断出它的输入/输出通道。

常见做法是直接改 `site-packages/ultralytics/nn/tasks.py`，但这样**换台机器就失效**。
本项目用 `registry.py` 在运行时打补丁：

```python
import registry          # 一行搞定
from ultralytics import YOLO
model = YOLO("yolov8s-improved.yaml")
```

`registry.py` 做的事：

- 用 `importlib` 按路径加载 4 个带连字符的文件（Python 无法直接 import 带 `-` 的模块名）；
- 把它们注入 `ultralytics.nn.tasks`；
- 在 `parse_model` 的分支链最前面插入三条分支（单输入 / 双输入 / 检测头），
  使通道推断正确。

补丁只在内存中生效，不改动任何安装文件；若 Ultralytics 版本变动导致注入失败，
会给出明确报错并打印需要手动加入的代码片段。

---

## 七、常见问题

**Q：`KeyError: 'MADConv'` / `globals()[m]` 报错**
A：没有先 `import registry`，或 `registry.py` 与模块文件不在同一目录。

**Q：加载 `yolov8s.pt` 报形状不匹配**
A：正常。自定义模块与检测头的层会跳过，只迁移主干/颈部能对上的部分，日志里会显示迁移了多少项。

**Q：`nc` 和数据集不一致**
A：不用管。`train.py` 会读 `data.yaml` 的 `nc` 并生成 `build/*_nc{n}.yaml` 再构建模型。

**Q：显存不够**
A：P2 尺度在 640 分辨率下特征图是 160×160，比较吃显存。可先 `--batch 4`，或把 YAML 里 P2 分支去掉只保留 P3/P4。

**Q：Windows 下 `PermissionError: [WinError 5]`**
A：多进程相关，把 `--workers 0` 即可（训练脚本已默认 4，按需改）。

---

## 八、结果

> 下表按你的实验填：

| 模型 | P | R | mAP50 | mAP50-95 | 参数量 | GFLOPs |
|---|---|---|---|---|---|---|
| YOLOv8s | | | | | 11.2 M | 28.6 |
| + MAD-Conv | | | | | | |
| + PCD-SPPF | | | | | | |
| + BPRF | | | | | | |
| + LTDA-Head（本文） | | | | | 9.1 M | |

---

## License

MIT
