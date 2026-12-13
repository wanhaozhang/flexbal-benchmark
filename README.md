# FlexBal Benchmark · EP32 200B

**每次改算子先测 `p90-on` 一次。改动有效时再补 `p50-on` 一次，确认常见负载没有回退。** 日常只看这两条固定路由，均用 78,080 接收容量，Timer OFF。

| 何时测 | 实际运行命令 | 观察重点 |
|---|---|---|
| 每次优化 | `python -B run.py p90-on --nodes 1256 --capacity 78080` | 高偏载下的主核 F+B MFU、反向耗时和完整 Event |
| 有余量时 | `python -B run.py p50-on --nodes 1256 --capacity 78080` | 中等偏载下同一指标有无回退 |

`python -B plan.py` 只打印第一条，`python -B plan.py --suite check` 打印两条。已测过本版本的第一条，直接补第二条即可。只比较同场景、同容量的不同版本。单独 ON 作业不能计算开启均衡的净收益。

**[上机指南](START_HERE.md) · [为什么选这两条](PLAN.md) · [最终验收和统计口径](docs/V2.1.md)**

| 项目 | 规格 |
|---|---|
| 拓扑 | 4 节点 × 8 卡，每卡 M4096，EP32 |
| 模型 | H3584，FFN1792，E256，Top8，8 个本地路由专家和 1 个同宽共享专家 |
| 数值 | MXFP8 W8A8，BF16 主权重、梯度和路由权重，SwiGLU |
| 算子基线 | [DeepEP 9088e83](https://github.com/WanhaoZhang/DeepEP/commit/9088e83ff6f33a789b0c1870ae74255068fab7d5)，相对 6cbf520 只有文档改动 |
| 负载 | 日常 P90，按需补 P50。最终验收使用冻结的 48 个分层样本 |
| 验证 | 本版已做 CPU 重建、数据审计和脚本回归。尚无本版 NPU 实测 |

## 从干净克隆开始

在仓库根目录运行。无需 NPU、训练原始日志或算子仓库。

```bash
python -m pip install -r requirements.txt
python -B generate.py
python -B verify.py --rebuild
python -B -m unittest -v test_protocol
python -B plan.py
```

已有 `reference/` 时跳过生成。日常只需要原有核心输入，无需准备扩展包。先在本地配置 `repo/` 和 `lab.local.json`，按[运行指南](START_HERE.md)协调设备后逐条运行。`python -B analyze.py` 会把通过验收的单次 ON 结果写入 `results/performance.csv`。

## 代码定版后再做大规模验收

运行 `python -B extras.py` 生成扩展输入，已有 `extensions/` 时跳过。`python -B plan.py --suite panel --batch 1` 只打印第 1 批，24 批每批 2 个固定样本。每个样本做 Fixed 和 ON 的正序、逆序配对，最终按 48 个样本的冻结权重汇总。详见[验收说明](docs/V2.1.md)。其他诊断用例保留在仓库，不进入日常或加权验收流程。

## 使用边界

从盘古训练采集的 384 维专家计数投影到 256 专家，来源卡、Top8 共选及顺序由脚本重构。单层回放不能还原整网训练收益。已有真实逐源 Top8 可用 [import_ids.py](import_ids.py) 单独导入。外部压力输入、极端样本和人工对照不计入盘古加权结果。

保留 `v2.0.0` 作为旧版对照。[cases.json](cases.json) 和 [extras.json](extras.json) 只保存重建所需的投影计数、种子、样本标识、权重和哈希。实验室环境、SSH 密钥、原始计数、逐 Token 输入、生成的路由、算子仓库和运行结果留在本地或实验室 Share。
