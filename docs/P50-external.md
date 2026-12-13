# P50 外部路由复核

本页的 P50 数字为原 `p50-on`。V2.3 日常主测已切换为[校准 P50](P50-corr.md)。本页用 CPU 估算来源分布和相邻 Token 的影响。没有新增默认作业，也没有用外部模型替换盘古分布。下文不提供设备耗时或 MFU 推断。

## 结果

按固定归属峰均比 1.5–2.0、迁移比例 9%–17% 筛选外部样本。下表列出各列中位数。对每帧保留专家总量和同一份 CPU 分配，分别使用采集或拼接的来源计数、按 P50 规则近似均摊的来源计数，以比例配额计算跨节点卡对。峰值倍数先逐帧相除再取中位数。

| 输入 | 样本数 | 峰均比 | 迁移比例 | ON 最忙跨节点卡对行数 | 相对均摊的峰值倍数 | 相邻 Token 的 Top8 平均交集 |
|---|---:|---:|---:|---:|---:|---:|
| dev_p50 | 1 | 1.742 | 13.02% | 1,029 | 1.00 | 0.391 |
| DODOCO | 8 / 480 | 1.886 | 15.61% | 1,392 | 1.35 | 无逐 Token 记录 |
| Core12345 中英文 MMLU | 43 / 116 | 1.772 | 11.85% | 1,436 | 1.39 | 2.253 |

两组外部样本的跨节点总行数相对均摊的绝对变化中位数均约 0.10%。总量接近时，单个卡对仍可能明显更忙。P50 适合做受控流水回归。涉及通信队列或 Token 重排的改动，建议在保留前再验证一条保序输入。这里的行数不包含副本权重与梯度传输，也不能直接换算成等待时间。

- [DODOCO](https://huggingface.co/datasets/bahnland/dodoco-moe-traffic-matrices) 只取 Qwen3.5-35B-A3B 的三域，步 8–15，按清单除去重计算，再核对每个源的 forward 发送矩阵及全局专家计数。相邻两步按 `2 × 原来源 + 步内偏移` 组成虚拟 32 源。入选的 8 帧仅来自 English 和 OPUS 第 0 层，覆盖有限。
- [Core12345](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace) 使用本地 DeepSeek-R1-AWQ prefill 池。中英文 MMLU 各 131,072 个 Token，58 层，按请求顺序连续切成 32 份。计算交集时跳过请求和卡边界。LiveCodeBench 只有 50,526 个 Token，仅用于局部性复核。来源 rank 为人工划分。这是推理路由，不能替代目标训练实测。

## 复算与可选导入

先按[上机指南](../START_HERE.md)准备核心输入。数据和明细 CSV 留在本地。复算命令读取指定根目录下的 `dodoco_data/` 原始数据及 `core_prefill/` 已整理池。后者每组需有 `{组名}_meta.json`、`{组名}_prefill.npy`（uint8，层 3–60 × Token × 8）和 `{组名}_requests.csv`（token_offset、n_tokens）。组名为 `mmlu`、`mmlu_ZH_CN`、`livecodebench`。若安装了六份 DODOCO 扩展，还会比对逐源计数。

~~~powershell
python -B p50_external.py audit D:\megamoe_train
~~~

结果默认写入 `checked/p50-external.csv`，重复运行可指定新的 `--out` 文件。采集池的请求选择和顺序会影响结果。

仅在需要时，单独导入本机冻结的中文 MMLU 第 52 层。导入只需指定 NPY，不依赖全量外部数据。脚本分别校验 int32 ID 内容和 NPY 文件摘要，拒绝覆盖已有 `traces/`。step 和 microbatch 的 0 是占位值。以下第一行仅操作本地，第二行在协调好设备后才运行。

~~~powershell
python -B p50_external.py import-l52 D:\megamoe_train\routes_core\core_main\dev\mmlu_ZH_CN\mmlu_ZH_CN_l52_contig.npy
python -B run.py trace00000-on --nodes 1256 --capacity 78080
~~~

该输入的最小容量为 58,880，因此必须显式指定 78,080 才能对齐日常容量。只比较同一条 L52 的不同版本，查看 `analyze.py` 输出的 `performance.csv`。`compare_on.py` 限于 P50/P90。L52 不进入最终加权样本。
