# FlexBal Benchmark · EP32 200B

**[下载 P50 × MoonEP 交互图](https://github.com/wanhaozhang/flexbal-benchmark/raw/refs/heads/main/docs/P50_MoonEP.html)** · [查看 HTML 源码](docs/P50_MoonEP.html) · [负载构造与校准方法](docs/P50-corr.md)

下载后用浏览器打开 `P50_MoonEP.html`，已克隆仓库可直接双击 `docs/P50_MoonEP.html`。数据已内嵌，离线可用，无需安装依赖或连接 NPU。

建议先在「均衡前后」点选最忙的 R16，看它原本负责的 57,075 行分到了哪些卡。再到「Planner 逐步回放」逐步查看 31 次配额分配，在「专家与来源配额」追踪一个 token 的 8 条路由，最后用「卡间流量」比较均衡前后的通信分布。「P50 怎么来」展示了从 384 个专家的真实计数到 256 个专家的 Top8 回放过程。

图中使用与 `p50corr-on` 相同的冻结路由 `dev_p50_corr`。真实日志只提供专家计数，来源和逐 token 路由由脚本合成。图中的负载与卡间行数由 CPU 复算，实际耗时和 MFU 需在 NPU 上测量。

## 日常性能测试

**每轮只跑一次 `p50corr-on`。** 固定 EP32、M4096、接收容量 78,080、Timer OFF。先在未改动的算子上留一次基线，再改一个变量，同条件测候选。两次保留各自的结果目录。

~~~powershell
python -B run.py p50corr-on --nodes 1256
python -B compare_on.py results/基线目录名 results/候选目录名
~~~

从旧版升级且已有 `reference/` 时，先执行一次 `python -B p50_corr.py` 生成 `calibrated/`。新克隆按下文运行 `generate.py` 即可。旧命令 `p50-on` 继续使用原输入。两者不能混比，首次切换请先用未改的算子重测基线。

第二行在两次作业都通过后运行，替换目录名。它会检查输入、物理分配、环境和输出，列出主核与完整 Event 的 F、B、F+B 时间及 MFU。单次对照只用于筛选改动。判断开启均衡的净收益还需同版本 Fixed → ON。

`python -B plan.py` 只打印一条命令。保留候选前才按需补一条 `p90-on` 作为压力回归，`python -B plan.py --suite check` 可查看两条命令。无需每天跑其他场景。

[P50 外部路由复核与可选 L52 导入](docs/P50-external.md)包含 DODOCO、Core12345 的 CPU 对照和通信热点分析。

**[校准方法与验收](docs/P50-corr.md) · [上机指南](START_HERE.md) · [为什么选这两条](PLAN.md) · [最终验收和统计口径](docs/V2.1.md)**

| 项目 | 规格 |
|---|---|
| 拓扑 | 4 节点 × 8 卡，每卡 M4096，EP32 |
| 模型 | H3584，FFN1792，E256，Top8，8 个本地路由专家和 1 个同宽共享专家 |
| 数值 | MXFP8 W8A8，BF16 主权重、梯度和路由权重，SwiGLU |
| 算子基线 | [DeepEP 1ed1355](https://github.com/WanhaoZhang/DeepEP/commit/1ed1355c85bf2b015b336ca80ee14458c4a524cf)，device Planner、proportional 配额 |
| 负载 | 日常使用校准后的 P50，按需补 P90。最终验收使用冻结的 48 个分层样本 |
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

已有 `reference/` 时跳过生成。缺少 `calibrated/` 时单独运行 `python -B p50_corr.py`。日常使用核心输入和校准后的 P50，无需准备扩展包。先在本地配置 `repo/` 和 `lab.local.json`，按[运行指南](START_HERE.md)协调设备后逐条运行。`python -B analyze.py` 会把通过验收的单次 ON 结果写入 `results/performance.csv`。

## 代码定版后再做大规模验收

运行 `python -B extras.py` 生成扩展输入，已有 `extensions/` 时跳过。`python -B plan.py --suite panel --batch 1` 只打印第 1 批，24 批每批 2 个固定样本。每个样本做 Fixed 和 ON 的正序、逆序配对，最终按 48 个样本的冻结权重汇总。详见[验收说明](docs/V2.1.md)。其他诊断用例保留在仓库，不进入日常或加权验收流程。

## 使用边界

从盘古训练采集的 384 维专家计数投影到 256 专家，来源卡、Top8 共选及顺序由脚本重构。单层回放不能还原整网训练收益。已有真实逐源 Top8 可用 [import_ids.py](import_ids.py) 单独导入。外部压力输入、极端样本和人工对照不计入盘古加权结果。

保留 `v2.0.0` 作为旧版对照。[cases.json](cases.json) 和 [extras.json](extras.json) 只保存重建所需的投影计数、种子、样本标识、权重和哈希。实验室环境、SSH 密钥、原始计数、逐 Token 输入、生成的路由、算子仓库和运行结果留在本地或实验室 Share。
