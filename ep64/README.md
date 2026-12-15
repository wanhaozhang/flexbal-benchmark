# EP64 · 200B · FlexBal W8A8

日常优化只跑 **P50 ON**。第一次留一份基线，每次只改一个流水策略。准备定版时再跑一次 P90，检查较大的热点、跨机副本和梯度归主压力下是否退化。要衡量重分配本身的收益，在同一帧、同一构建上配对跑 Fixed 和 ON。

本目录独立于 EP32 启动器。沿用 200B 单层训练规格，8 节点 × 8 卡，EP64，每卡 4,096 token，H3584，FFN1792，256 个路由专家，Top8，**每卡 4 个原属专家、4 个副本槽**，另有一个同宽共享专家。共 262,144 个 token、2,097,152 条分派。共享专家不占 Top8。

## 1. 只生成需要的一帧

以下命令都在仓库根目录执行。可把整个 `ep64/` 目录单独拷走。首次生成在 CPU 执行，建议独立 Python 环境。无需 DeepEP、NPU 或原始日志。在已有训练环境中不要为生成器强行更换 NumPy。

~~~bash
python -m pip install numpy==2.5.5
python ep64/generate.py
python ep64/generate.py --verify
~~~

默认写入 `ep64/out/p50/`，拒绝覆盖。指定 `--out` 可改用共享目录。可选命令如下，日常不用执行。

~~~bash
# 需要跟踪逐 token 物理位置时，额外导出两份文件
python ep64/generate.py --case p50 --export --out ep64/out/inspect
# 定版回归时才生成另一帧
python ep64/generate.py --case p90
~~~

| 文件 | 使用方式 |
|---|---|
| `routes.npy` | 算子输入。int32 [64,4096,8]，轴为来源卡、源内 token、TopK 下标。逻辑专家编号 0–255。Fixed 和 ON 必须使用同一文件 |
| `meta.npz` | CPU 参考。global_counts [256]，source_counts [64,256]，allocation_cpu [256,64]，source_quota [64,256,64]，peer_rows_off / peer_rows_on_cpu [64,64]，slot_expert / slot_rows [64,8] |
| `manifest.json` | 来源、种子、逻辑路由 SHA256、Fixed/ON 计划摘要、迁移和通信指标。与 [frozen.json](frozen.json) 核对 |
| `physical_ids.npy`、`slots.csv` | 仅 --export。CPU 重建的执行位置与分片行数。物理 ID = 执行卡 × 8 + 槽号。原属槽 0–3，副本槽 4–7。**不要把物理 ID 传给 --routes** |

~~~python
import numpy as np
from pathlib import Path
p = Path("ep64/out/inspect")
ids = np.load(p / "routes.npy")
pos = np.load(p / "physical_ids.npy")
s, t = 0, 0
print("逻辑专家", ids[s,t], "原属卡", ids[s,t] // 4)
print("执行卡", pos[s,t] // 8, "槽号", pos[s,t] % 8)
with np.load(p / "meta.npz") as m:
    np.testing.assert_array_equal(m["slot_expert"].ravel()[pos], ids)
~~~

## 2. 为什么选这两帧

[select_cases.py](select_cases.py) 检查了 8 份记录 × 100 轮 × 19 层。每条有 384 个专家计数，合计 1,572,864 行。按专家编号连续 6 个组成一个虚拟 rank，每组拆为两个三元组。将 (a,b,c) 投影为 ((4a+2b)/3,(2b+4c)/3)，按 rank、组内专家两级最大余数法取整。总行数变成原来的 4/3，每卡预算与按比例缩放的原始计数误差小于 1 行。这里的 rank 是虚拟映射，不能据此推断原始训练的 EP 拓扑。

在全部 15,200 帧上重算固定归属峰均比，P50、P90、P99 分别为 2.3273、3.5031、4.5394。用目标分位 ±2.5 个百分点内的候选，在 rank 峰值之外兼顾节点峰值、专家峰值、迁移比例、副本数、跨机副本数、单卡最大外发副本数、最热槽、最忙卡 256 行块数。距离用区间宽度和四分位距归一化，具体权重见 `choose()`。选帧没有使用任何耗时结果。记录 ID 与两个投影向量在 [recipes.json](recipes.json)。

| CPU 复算 | P50 日常 | P90 回归 |
|---|---:|---:|
| 记录者 / iteration / 层，microbatch 0 | 384 / 59 / 17 | 128 / 34 / 13 |
| 实际分位 | 49.92% | 89.98% |
| 固定归属峰均比 | 2.326× | 3.502× |
| 最忙卡行数 Fixed → ON | 76,204 → 32,768 | 114,768 → 32,768 |
| 换卡执行的路由 | 391,663（18.68%） | 657,170（31.34%） |
| 副本总数 / 跨节点 | 63 / 56 | 63 / 56 |
| 最大物理专家行数 | 24,349 | 31,339 |
| 最忙跨节点有向卡对 Fixed → ON | 1,609 → 740 | 2,498 → 746 |
| 最忙有向节点对 Fixed → ON | 40,456 → 34,001 | 46,889 → 34,185 |
| 跨节点总行数 Fixed → ON | 1,838,285 → 1,836,799 | 1,837,630 → 1,836,334 |
| ON 跨节点卡对变异系数 | 13.74% | 15.29% |
| 相邻 Top8 平均交集 | 2.258 | 2.380 |

真实输入仅提供边际计数。沿用 [P50corr](../docs/P50-corr.md) 的完整行交换与源内排序方法，先构造每行 8 个互异专家，再模拟来源偏好和相邻 token 相关性。交换前后的 Top8 行多重集合完全一致。外部推理数据只启发合成策略，表中通信量并非实测训练流量。没有原始逐 token 路由、真实门控概率或激活。两个场景均为静态单帧，不能外推全网收益，也未覆盖多微批并存、同一接收卡多个副本等情况。

CPU 模型对齐 [DeepEP 3dc9d78](https://github.com/WanhaoZhang/DeepEP/commit/3dc9d78d9301160d8d759009fa58e3e94e913211) 的 device 贪心分配和 proportional 配额。每步最大富余方填满最大缺口，允许该方随后变成接收方。按剩余目的配额和专家行数贪心切分。**EP64 没有 EP32 的 256 行小片段原地保留**。副本按行数降序、同量专家 ID 降序排槽。按目的卡升序，以最大余数法分配各来源配额，再按源内 token、TopK 次序消耗。每卡实际行数相同也可能出现热槽、权重搬运和 dW 归主长尾，行数并不等价于链路字节或耗时。

## 3. 接入算子

已有整网或算子测试入口时，只需加载逻辑路由 `routes.npy`，按 EP 组内 rank 取 `ids[rank]`，保持全局专家编号，使用 `manifest.json` 对齐设置。loader 不应再次打乱 token 或从物理专家编号反推 Top8。接收容量统一为 **114944**（两帧 Fixed 峰值上取整到 256 行）。先核实目标环境的 SHMEM 与显存容量，不能通过截断路由或缩小 M 来替代正式规格。

仓内也提供了 [worker.py](worker.py)，适用于已部署的 8×8 Linux 集群。要求与源码匹配的 Timer-OFF W8A8 wheel、CANN、torch_npu、SHMEM、HCCL/Gloo 和可写共享输出目录。以下用 DEEPEP_SRC 表示对应的 DeepEP Git 工作树。请用自己的路径和集群启动参数。先在 CPU 核对驱动接口和输入。

~~~bash
python ep64/worker.py --repo "$DEEPEP_SRC" --check
python ep64/worker.py --repo "$DEEPEP_SRC" --check --mode fixed
~~~

在每个节点使用同一份输入和实验编号，NODE_RANK 分别为 0–7。MASTER_ADDR 指向节点 0，MASTER_PORT 及下一端口需可用。按实际集群设置 GLOO_SOCKET_IFNAME 和通信环境。若容器主机名重复，EP64_NODE_ID 应设置为各物理节点稳定且不同的标识。OUT 为同一共享目录，BLOCK 为本次对照编号。每次启动须使用新输出路径。

~~~bash
export OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:$((MASTER_PORT+1))"
MODE=on
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
  ep64/worker.py --repo "$DEEPEP_SRC" --input ep64/out/p50 \
  --block "$BLOCK" --mode "$MODE" --output "$OUT/$BLOCK/$MODE"
~~~

八节点均成功退出后，在一个节点汇总。只有需要重分配对照时，沿用同一 BLOCK 和同一构建，改用 MODE=fixed 再跑一遍。

~~~bash
python ep64/score.py "$OUT/$BLOCK/on/report.json"
python ep64/score.py "$OUT/$BLOCK/on/report.json" --baseline "$OUT/$BLOCK/fixed/report.json"
~~~

比较两版流水时使用同一个 BLOCK 和两份不同的输出路径，两次都用 ON，将旧版 report.json 作为 --baseline。配对要求同一输入、节点顺序、驱动和协议。Fixed → ON 还核对 Git 提交与已加载的 MegaMoE 扩展哈希。请自行确保源码与安装 wheel 对应。

- worker 在内存中适配上游测试驱动的导入顺序、BF16 参考 dW、有限值检查和预热前的 64 卡验证。不会改动 DeepEP 工作树。上游驱动发生不兼容修改时先更新适配器。仅加载可信的 DeepEP 源码。
- 同物理分组逐位比对 8 项输出和梯度，检查 UDMA mask 31、计划摘要、512 份未拆分 dW 相对 L2 ≤ 0.02。此阈值用于回归筛查。改动 Planner 或槽位语义时须建立新参考，不能混报流水收益。
- 5 次预热、30 轮样本。完整 Event 和独立主核 profiler 分别统计。每轮先取同卡配对 F+B，再取 64 卡最大值，报告 P50、P95、慢卡和 MFU。每卡名义峰值 864 TFLOP/s，含共享专家的 F+B 理想时间 4.932501504 ms。单次配对用于筛选，定版建议轮换顺序复测。

## 4. 复核

~~~bash
# 有原始日志时，复算所有帧计数与选帧结果，不生成任何路由文件
python ep64/select_cases.py /path/to/ep_load-512-261211-pangu
# 两帧在内存中复算。若设置了 DEEPEP_SRC，还核对上游 NumPy 配额、计划摘要和逐条物理 ID
python ep64/test_ep64.py -v
~~~

已在 CPU 上复算原始计数，核对两帧路由、参考配额、物理映射以及上游参数入口。**尚未在 64 卡设备上验证精度、运行时资源及性能。**
