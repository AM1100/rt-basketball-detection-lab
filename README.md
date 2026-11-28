# RT 视觉组｜篮球单帧检测练习

本仓库对应飞书[《神经网络基础》](https://gcnhkq914dqv.feishu.cn/wiki/AeyTwVXcyism4Okm2CKclAHenjf)。你会用同一个回放与评测入口对照预训练权重和小规模微调，保留每帧输出、场景统计与复验记录。

## 仓库文件

- `annotations.csv` 是 55 张图的人工核对标注，按视频来源划分。帧号从 0 开始。框为原图像素下的 `x1,y1,x2,y2`。四列均空表示无球。
- `sources.json` 记录视频来源、署名与 SHA-256 校验值。公开视频为 CC BY 4.0，抽帧、缩放和标注为本练习所作改动。RT 视频沿用组内公开练习仓库的分享范围。
- `lab.py` 提供数据准备、CPU 微调、固定帧评测和逐帧回放。对命令加 `--help` 可查看参数。

## 跑通起始材料

课程与本仓库共用项目下的 .venv，依赖版本与课文一致。Ubuntu 或 WSL 需有 python3-venv 和 curl。若创建虚拟环境时报缺少 ensurepip，先安装 python3-venv，再运行环境配置。提交作业时使用个人 Fork 中的工作分支。

```bash
git clone https://github.com/Ecrypted-Data/rt-basketball-detection-lab.git
cd rt-basketball-detection-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
python lab.py prepare
python lab.py replay --source data-src/rt.mp4 --limit 8 --output runs/replay-start.jsonl
```

`prepare` 会从清单中的链接下载原始视频和预训练权重，校验后生成 YOLO 格式数据。重复运行复用已校验的素材。准备完成后，可用 `python lab.py train` 做一次微调，权重在 `runs/lesson-fit/weights/best.pt`。回放默认使用初始权重。

`python lab.py eval --split val --output runs/val-baseline.jsonl` 会输出逐帧结果和分组汇总。用 `--weights`、`--imgsz`、`--conf` 改变要比较的条件，每次给结果一个不同的文件名。方案定下来后再选 `--split test`。具体提交和验收要求见飞书正文。

## 任务六的尺寸核对入口

已准备好素材后，在激活的项目环境中安装导出与推理所需的两个依赖。按题面自行导出固定尺寸的 ONNX 模型，再调用核对入口。

```bash
python -m pip install -c requirements.txt onnx==1.19.1 onnxruntime==1.32.0
python compare_onnx.py --onnx ./yolo11n.onnx --output submission/task06/backend-comparison.json
```

入口记录 PyTorch 的实际输入张量尺寸、ONNX 的固定输入尺寸和三张指定素材的原图坐标输出。请根据题面的配对规则核对输出并写下切换判断。若导出工具要求安装简化器，可以在导出时设置 `simplify=False`。

## 保存作业材料

将需要交付的复现代码、配置及精简结果放在 `submission/task01/` 至 `submission/task06/` 等可提交目录，README 写明每题的复跑入口。仓库会忽略 `runs/`、生成的数据集和模型权重。需要验收的日志或对照表可复制到对应提交目录，截图和 CVAT 导出包也可以在问卷对应的附件题提交。

## 怎样读结果

每帧都有帧号和相对视频起点的时间。模型结果为空时，`detections` 是空列表。评测用原图坐标，匹配门槛固定为 IoU 0.50。标注触碰原图边界的有球帧归为 `edge`，其余完整框的短边折算到长边 640 后不超过 36 像素归为 `small`，再其余的为 `regular`。无球时为 `empty`。计数采用「匹配帧数 / 有球帧数」和「误报帧数 / 无球帧数」。

训练为 33 帧，来自 PLOS ONE 同一球馆的补充视频 S1、S2、S3、S6、S7 和 S9。验证为 RT 练习视频的 14 帧，测试为另一场比赛罚球视频的 8 帧。统计只代表这一组教学样例。

## 六项作业复跑

实际环境是原生 Ubuntu，项目 `.venv` 使用 Python 3.12.15 和 CPU 版 PyTorch。依赖版本及解释器路径在 [环境核验](submission/task01/environment.json)。使用上面的安装步骤（包括 ONNX 两项），先运行 `python lab.py prepare` 校验素材和权重。以下命令在项目根目录执行。

```bash
# 任务一
python lab.py replay --source data-src/rt.mp4 --imgsz 640 --conf .10 --output runs/replay-full.jsonl
PYTHONPATH=. python submission/build_results.py 1

# 任务二：向已运行的 CVAT 用 SDK 提交人工矩形，并由 CVAT 导出。
# CVAT_USER 和 CVAT_PASSWORD 由本机设置，不写到仓库。
python -m pip install cvat-sdk==2.84.0
PYTHONPATH=. python submission/task02/export_cvat.py --host http://localhost:18080
PYTHONPATH=. python submission/build_results.py 2

# 任务三：同一组 14 张 RT 验证图
python lab.py eval --split val --imgsz 640 --conf .10 --output submission/task03/a.jsonl
python lab.py eval --split val --imgsz 320 --conf .10 --output submission/task03/b.jsonl
python lab.py eval --split val --imgsz 320 --conf .25 --output submission/task03/c.jsonl
PYTHONPATH=. python submission/build_results.py 3

# 任务四：相同预训练权重，两组各五轮训练
PYTHONPATH=. python submission/task04/train_pair.py
python lab.py eval --split val --weights runs/task04/full/weights/best.pt --imgsz 640 --conf .25 --output submission/task04/full.jsonl
python lab.py eval --split val --weights runs/task04/freeze10/weights/best.pt --imgsz 640 --conf .25 --output submission/task04/freeze10.jsonl
PYTHONPATH=. python submission/build_results.py 4

# 任务五：独立 Jackson 测试
python lab.py eval --split test --imgsz 416 --conf .10 --output submission/task05/test.jsonl
PYTHONPATH=. python submission/build_results.py 5

# 任务六：导出 yolo11n.onnx，然后运行原仓库双后端入口并核对切换标准
PYTHONPATH=. python submission/task06/export_compare.py
```

- [任务一](submission/task01/)：rt-100 的预训练模型框覆盖球，标签 sports ball，置信度 0.512906。rt-200 回放保留空列表，rt-225 有球。JPEG 原图和由其生成的翻转 PNG 的中心为 (78.69, 210.83) 和 (281.92, 211.28) px，得分为 0.251331 和 0.280921。卷积的共享权重能在不同位置检测局部图案。左右翻转会改变局部纹理方向和上下文，置信度可发生变化。逐帧回放读视频帧，单图读 JPEG，二者得分分别保存。
- [任务二](submission/task02/)：按原图手工框选可见球，类 0 为 basketball。rt-125、rt-150、rt-200 均为 360×640，前两图有框，rt-200 保留无球图。plos02-055 是 1920×1080，有框。用导出 TXT 及每张原图各自的宽高还原后做叠图，以像素坐标验证四条边。
- [任务三](submission/task03/)：A/B/C 的有球匹配为 4/12、3/12、2/12，边缘球为 1/2、0/2、0/2，无球误报均为 0/2。第 25 帧 A 无框，B/C 匹配。第 275 帧 A/B 匹配，C 因 B 的置信度只有 0.156102 而无输出。A 匹配 145 帧，150 帧三组均漏检。保留 640/0.10 优先覆盖边缘球，若必须上 320，则选 0.10 并人工复核边缘帧。
- [任务四](submission/task04/)：33 张 PLOS 训练图，14 张独立 RT 验证图。训练同为 CPU、416 输入、每批 8 张、AdamW、初始学习率 0.001、种子 42、5 轮。全量方案会优化框架允许训练的参数，冻结方案将模型模块 0–9 的参数排除在梯度更新之外。DFL 固定权重遵循框架默认设置。训练集驱动梯度更新，验证集用来评估并按指标保存 best.pt。在固定评测口径下两组都为 0/12 匹配、0/2 无球误报，当前证据无法选出更好的一组。每轮日志与单独推理评测分开放置。
- [任务五](submission/task05/)：rt-125 回归 RT 验证，jackson-011 回归 Jackson 测试。六段 PLOS 归训练、RT 归验证、Jackson 归测试。固定 416 / 0.10 / IoU≥0.50 后运行。7 张有球图全漏检。Jackson 035 的唯一预测与人工框 IoU 为 0，记一个多余框及有球漏检。059 无球无输出。其余有球帧和 035 的错框都需人工复核，本段不足以自动定位球。
- [任务六](submission/task06/)：FP32 固定 [1,3,416,416]、opset 17、禁用矩形自动补边、同一套预处理和后处理。rt-100 两框 IoU 0.99999951，置信度差 0.00000006，rt-150 和 rt-200 的空输出一致。三张图满足切换标准。150 帧边缘球两端均漏检，结论限于后端一致性。

结果图保留原图并叠加人工框或预测框。Jackson 035 图裁为展示尺寸并叠框，源视频作者 TonyTheTiger。PLOS 研究录像源作者 Frane Erčulj 与 Erik Štrumbelj，作业中使用抽帧和叠框图。两组素材使用 CC BY 4.0，原视频和来源页见 [sources.json](sources.json)。
