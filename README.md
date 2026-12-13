# FlexBal Benchmark · EP32 200B

用相同路由、输入和权重回放一层 MegaMoE W8A8，分别测 **Fixed → ON 重分配净收益** 和 **Native → ON 接入总收益**。正式计时为 Timer OFF，32 卡同一轮完整 F+B 取最大值。主核和完整 Event 各自报告前向、反向、合计时间和 MFU。

**[上机指南](START_HERE.md) · [V2.1 统计与负载设计](docs/V2.1.md) · [112 帧 CPU 指标](docs/topology.csv) · [投影方法](PLAN.md)**

| 项目 | 规格 |
|---|---|
| 拓扑 | 4 节点 × 8 卡，每卡 M4096，EP32 |
| 模型 | H3584，FFN1792，E256，Top8，8 个本地路由专家和 1 个同宽共享专家 |
| 数值 | MXFP8 W8A8，BF16 主权重、梯度和路由权重，SwiGLU |
| 算子基线 | [DeepEP 9088e83](https://github.com/WanhaoZhang/DeepEP/commit/9088e83ff6f33a789b0c1870ae74255068fab7d5)，相对 6cbf520 只有文档改动 |
| 负载 | V2 原 22 场景 34 帧，增加 10 个受控对照、8 个极端案例、48 个分层样本，可选 12 个外部压力输入 |
| 验证 | 本版已做 CPU 重建、数据审计和脚本回归。尚无本版 NPU 实测 |

## 从干净克隆开始

在仓库根目录运行。无需 NPU、训练原始日志或算子仓库。

```bash
python -m pip install -r requirements.txt
python -B generate.py
python -B extras.py
python -B verify.py --rebuild
python -B -m unittest -v test_protocol
python -B plan.py
```

默认生成 **88 个场景共 100 帧**。如本地有 V1 或原始 78 帧 ZIP，首次生成时把 `python -B extras.py` 换成 `python -B extras.py --v1 ../Pangu200B_EP32_Benchmark` 或 `python -B extras.py --archive /path/to/FlexBal_EP32_78_inputs.zip`，可得 **100 个场景共 112 帧**。两种生成器拒绝覆盖现有目录，已有输入时跳过生成。生成过程逐一匹配冻结路由的 SHA256。

`plan.py` 仅打印建议的十条命令。先在本地配置 `repo/` 和 `lab.local.json`，按[运行指南](START_HERE.md)协调设备后逐条运行。`python -B analyze.py` 从原始报告重算结果，只有声明了同一 block、按顺序跑齐且环境一致的作业才参与比较。无 block 的旧报告和单独 ON 作业可用于诊断。

## 使用边界

从盘古训练采集的 384 维专家计数投影到 256 专家，来源卡、Top8 共选及顺序由脚本重构。单层回放不能还原整网训练收益。已有真实逐源 Top8 可用 [import_ids.py](import_ids.py) 单独导入。外部压力输入、极端样本和人工对照不计入盘古加权结果。

保留 `v2.0.0` 作为旧版对照。[cases.json](cases.json) 和 [extras.json](extras.json) 只保存重建所需的投影计数、种子、样本标识、权重和哈希。实验室环境、SSH 密钥、原始计数、逐 Token 输入、生成的路由、算子仓库和运行结果留在本地或实验室 Share。
