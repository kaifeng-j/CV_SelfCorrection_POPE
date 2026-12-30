# 基于条件式多视图复核的物体存在性问答自纠错

本项目使用 Qwen2.5-VL-3B-Instruct 回答 POPE 物体存在性问题。给定原图和问题，第一次直接回答，第二次隐藏原答并要求描述证据。仅当有效的第二次判断与初答冲突时，才把原图与四张重叠局部视图一次性送入同一模型。两次验证一致才改答。模型参数保持冻结。

## 1　先复核结果（无需 GPU）

从仓库根目录运行以下命令，只使用 Python 3.11 标准库。此路径读取已保存的判断，不会启动模型。

```bash
python scripts/replay.py
python scripts/test_replay.py
```

- `reported/votes.csv` 来自原实验四组 JSONL。前 30 条是调试记录，后 600 条是测试记录。仅保留类别、分片行号、图像与图文对的本地分组编号、二元标签和模型判断。按首次出现次序分配组号。没有图片、问题原文和自由生成文本。
- `direct` 和 `critique` 表示直接回答和带原答反思，`evidence` 表示全图证据回答的解析结果，`verification` 是无法解析时回退初答后的值，`local` 是多图回答，`ours` 是完整方法。未触发的多图判断记作 `not_triggered`。
- 脚本输出到 `results/replay/`，其中 `summary.csv` 含各组的混淆矩阵及指标，`conflicts.csv` 为 114 条分歧，`audit.json` 为按图像分组的统计结果。相同文件在 `reported/` 中有参照副本。重采样固定种子 42，以图像为单位有放回抽样 10000 次，取有序差值下标 floor(p×9999)，p 分别为 0.025 和 0.975。
- 单元测试中使用了历史结果作为回归检查。更换数据或权重时，应按新结果解释差异，切勿把历史结果用于生成新预测。

## 2　数据、模型及代码参考

|资源|用途|
|---|---|
|[POPE 原始仓库](https://github.com/RUCAIBox/POPE) 与 [EMNLP 论文](https://aclanthology.org/2023.emnlp-main.20/)|问题定义、负例类型与指标参考|
|[POPE 数据集下载地址](https://modelscope.cn/datasets/lmms-lab/POPE) 和 [Hugging Face 镜像入口](https://huggingface.co/datasets/lmms-lab/POPE)|原实验使用 ModelScope 的 Full 目录和分片行号，请勿混用行序不同的版本|
|[COCO](https://cocodataset.org/)|原图来源，图像版权归原权利人|
|[模型权重](https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct) 与 [官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)|参考模型加载、多图预处理、聊天模板与生成接口|
|[VISCO](https://arxiv.org/abs/2412.02172)、[V*](https://arxiv.org/abs/2312.14135)|分别作为回查及局部视觉搜索的相关研究，不是运行依赖|

原项目脚本按课程任务组织了抽样、不同提示、裁剪、冲突判断和评测。补充脚本用于回放、按图像统计及测试。没有调用上述论文仓库中的评测或纠错程序，仓库不分发模型权重、图片和原始数据集。资源使用须遵守各自的许可。代码整理、离线分析及文档编写使用了 AI 辅助。

## 3　从模型重新推理（需要 GPU）

原始记录为 Ubuntu 22.04、Python 3.11.15、RTX 4090 24 GB、PyTorch 2.6.0+cu126、torchvision 0.21.0+cu126、Transformers 4.51.3。请在独立环境下使用兼容的 CUDA 版 PyTorch 与 torchvision。以下命令按原实验的 Linux 目录编写。依赖版本按实验环境记录，并非所有硬件上的兼容性保证。

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
mkdir -p data models results
modelscope download --model Qwen/Qwen2.5-VL-3B-Instruct --local_dir models/Qwen2.5-VL-3B-Instruct
modelscope download --dataset lmms-lab/POPE --local_dir data/POPE
python scripts/prepare_data.py
```

期望路径为 `data/POPE/Full/{random,popular,adversarial}-00000-of-00001.parquet`。各分片需要 image、image_source、question、answer 字段。先按图像来源划出互斥候选池，再在每类正、负问题中分别抽取 5 条调试、100 条测试。随机种子为 42。

```bash
python scripts/run_direct.py
python scripts/run_critique.py
python scripts/run_verification.py
python scripts/run_ours.py

python scripts/run_direct_test.py
python scripts/run_critique_test.py
python scripts/run_verification_test.py
python scripts/run_ours_test.py
python scripts/evaluate.py
python scripts/extract_cases.py
python scripts/replay.py --raw results --samples data/samples --out results/fresh
```

上述步骤会在 results 目录中写入同名输出，重跑前请保留个人实验记录。最后一条命令校验 8 份输出与 2 份输入清单，核对原答传递、标签、复核触发、最终决策及图像隔离。对于同一图文对预测不一致的情形，脚本停止以提示核验。模型或数据修订、硬件及运行库差异可能影响预测。

## 4　实验摘要与可选分支

|方法|准确率 %|精确率 %|召回率 %|F1 %|误报率 %|纠正 / 误改|逻辑调用数|
|---|---:|---:|---:|---:|---:|---:|---:|
|直接回答|85.50|95.32|74.67|83.74|3.67|0 / 0|600|
|带原答反思|85.33|96.09|73.67|83.40|3.00|3 / 4|1200|
|全图证据验证|83.17|78.51|91.33|84.44|25.00|50 / 64|1200|
|条件式多视图复核|86.33|93.95|77.67|85.04|5.00|9 / 4|1314|
|仅复查初答为否的题（事后回放）|86.33|93.95|77.67|85.04|5.00|9 / 4|1079|

完整方法相对于直接回答净增加 5 个正确判断，误报多 4 条。按图像重采样的准确率差 95% 区间约为 [−0.17, 1.97] 个百分点。去重后 571 对，直接回答和完整方法准确率分别为 85.64% 和 86.51%。

最后一行使用已观察的预测进行事后重放，235 次省略均发生在初答为“是”的样本。逻辑调用按每种流程从头独立运行计数，一次五图生成算 1 次。此处未测量加速比，也没有独立新样本验证。若初答误报，单向策略没有纠正机会。可在已生成 direct_test_600.jsonl 的条件下运行以下两条命令另行实测，写入带 _negative 的新文件。此可选 GPU 分支已做语法检查，尚未在 GPU 上复跑。

```bash
python scripts/run_verification_test.py --negative-only
python scripts/run_ours_test.py --negative-only
```

