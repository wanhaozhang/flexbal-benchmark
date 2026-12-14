# EP32 P50corr 单帧路由回放

只需 replay.py。脚本内置一帧 384 个专家计数、用于说明分位数的历史直方图摘要、校验哈希与可视化模板。运行时只需要 Python 和 NumPy，无需原始日志、Git 仓库、模型权重或 NPU。

## 运行

推荐使用 64 位 Python 3.12–3.15 和 NumPy 2.5.5。本次验证环境为 Python 3.15.2 和 NumPy 2.5.5。

~~~bash
python -m pip install numpy==2.5.5
python replay.py --out my_p50
~~~

双击 my_p50/P50_replay.html，查看全部 131,072 个 token。若要另外导出 1,048,576 行 CSV，同时把示例改为 R0 的 token 1699，指定另一个空目录运行以下命令。完整 CSV 加表头有 1,048,577 行，超过 Excel 单表上限，建议用 Python 读取。

~~~bash
python replay.py --out my_full --csv --token 0 1699
~~~

## 数据来源与构造

- 2026-12-13 的 dev_p50_corr，基于 [FlexBal benchmark 30ce280](https://github.com/wanhaozhang/flexbal-benchmark/tree/30ce280)，算子 e2d0e38。EP32，每源 M4096，H3584，F1792，E256，Top8。每卡 8 个原属槽、8 个副本槽。1 个共享专家在来源卡独立执行，不计入 Top8。容量 78,080，device 规划，proportional 来源配额，按连续 8 卡一节点建模。
- 日志只记录计数。记录者 0、iteration 7、layer 3、microbatch 0 的投影峰均比为 1.742，约处于 15,200 帧的第 49.8 百分位。脚本不重新扫描全量历史。P50 在这里表示负载分位。
- 每 12 个专家作为一组，每个三元组 (a,b,c) 投影为 ((2a+b)/3,(b+2c)/3)，按两级最大余数法取整。用种子 20261213 重构互异 Top8，再用 20261216 按来源偏好交换整行、校准相邻重叠。这复现的是 benchmark 的合成路由。无法从计数恢复训练时的真实逐 token 选择、门控概率或实际激活。
- 先用最重卡补最大缺口，再按专家余量拆分。跨节点小片段按每个原属卡 256 行预算保留。按执行卡号升序从剩余来源量中按比例取配额，同余数优先小来源号。每个来源内按 token、TopK 顺序消耗同一专家的配额。逻辑专家不变，变化的是执行卡和槽。
- 原始输入 NPY 字节哈希、计划摘要、32 卡槽位映射与槽行数哈希均需匹配昨天的作业。设备快照中计划摘要包含由设备计数和分配重算的来源配额。逐条 physical ID 为 CPU 重建，并与 e2d0e38 的 remap_physical_ids_fast 全量比对过。没有逐条设备物理 ID 转储，也没有进行新的性能测试。

## 输出

| 文件 | 内容 |
|---|---|
| dev_p50_corr.npy | int32 [32,4096,8]，来源卡、源内 token、TopK 位置对应的逻辑专家 |
| physical_ids.npy | 相同索引，值为执行卡 × 16 + 物理槽 |
| distribution.npz | owner_rank、exec_rank、exec_slot 同上形状。slot_expert 和 slot_rows 为 [32,16]，空副本标 -1。source_counts [32,256]、allocation_cpu [256,32]、source_quota [32,256,32] 分别表示来源×专家、专家×执行卡、来源×专家×执行卡 |
| ranks.csv / peers.csv | 按卡汇总的行数与去重 token 数、来源到目标卡的路由行数。跨卡行数不等于通信字节 |
| slots.csv / experts.csv | 全部槽位、逻辑专家对应的非零分片 |
| steps.csv / moves.csv / quota.csv | 卡间规划步骤、专家拆分候选及 kept 标识、非零来源配额。kept 为真表示留在原卡 |
| example.csv / routes.csv | 单 token 示例、可选全量路由明细。CSV 的 k 从 0 开始，页面 Top 1 对应 k=0 |
| validation.json | 哈希、迁移行数、受影响 token 数及副本数 |

## 例子

~~~python
import numpy as np
from pathlib import Path
p = Path("my_p50")
ids = np.load(p / "dev_p50_corr.npy")
pid = np.load(p / "physical_ids.npy")
with np.load(p / "distribution.npz") as data:
    np.testing.assert_array_equal(data["slot_expert"][pid // 16, pid % 16], ids)
    for t in (1698, 1699):
        k = np.flatnonzero(ids[0, t] == 145)[0]
        print(t, k, divmod(int(pid[0, t, k]), 16))
~~~

同为逻辑专家 E145，R0 的 token 1698 在 R5 槽 8 执行，1699 在 R12 槽 8 执行。原属卡均为 R18。
