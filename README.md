# FlexBal Benchmark · 200B · EP32 / EP64

## EP32 · VLM15-S18

[整网角色回放与上机说明](vlm15/README.md) · 单帧 200B，针对 flexbal_train 的 FP32 dW。按一次整网采集逐卡匹配副本数与归主角色，Top8 为合成输入。独立于 P50-corr。

## EP64 · 8 机 64 卡

**[生成与上机指南](ep64/README.md)** · [路由生成器](ep64/generate.py) · [两帧 CPU 参考](ep64/frozen.json)

在仓库根目录执行 `python ep64/generate.py`，默认只生成一帧 P50，输出到 `ep64/out/p50/`。日常跑 ON，定版再按需生成 P90。EP64 取每卡 4 个原属专家、4 个副本槽，独立从 15,200 条盘古计数投影选帧。下面的图册、回放和根目录启动命令仍用于 EP32。

## EP32 分析目录

**[下载完整离线图册 ZIP](https://github.com/wanhaozhang/flexbal-benchmark/archive/refs/heads/main.zip)** · [目录页源码](index.html)

解压整个仓库后双击根目录的 `index.html`。23 张交互图可按阶段、提交号和关键词筛选。保留目录结构即可离线跳转，无需启动服务。GitHub 文件页显示 HTML 源码，图中的外部源码链接需要相应访问权限。

2026 年 12 月 13–14 日的 P50corr 分析中，配对主核最快版 `2b90836` 为 **8.1711 ms / 60.36% MFU**，同版完整 Event 为 8.7464 ms / 56.39%。核内 Timer 来自另一版 `dca04e7`。CPU 模型的双向 80% 是条件推演，尚待实测。

| 分类 | 图表 |
| --- | --- |
| 负载与分配 | [逐 token 路由回放](replay/P50_replay.html) · [MoonEP 的 32 卡分配图](docs/P50_MoonEP.html) |
| 算子原理与流水 | [一个专家，两张卡](analysis/pipeline/FlexBal-EP32-P50-principle.html) · [前反向流水总览](analysis/pipeline/FlexBal-EP32-P50-flow.html) · [当前流水与理想流水](analysis/pipeline/FlexBal-EP32-P50-ideal.html) |
| 正式性能与版本对照 | [主核最快版的 30 轮轨迹](analysis/perf/P50corr_2b90836_Profiler.html) · [FlexBal ON 与 Native](analysis/perf/P50corr_compare.html) · [五版优化记录](analysis/perf/P50corr_evening.html) · [分组 dP 与 Native](analysis/perf/P50corr_dp_native.html) |
| 核内打点与瓶颈 | [慢卡与阶段边界](analysis/timer/P50_ON_Timer.html) · [前向逐核图 · 隐藏等待](analysis/timer/TimerON_forward_work.html) · [反向逐核图 · 隐藏等待](analysis/timer/TimerON_backward_work.html) · [前向逐核图 · 含等待](analysis/timer/TimerON_forward_full.html) · [反向逐核图 · 含等待](analysis/timer/TimerON_backward_full.html) |
| CPU 建模与优化 | [V3 关键路径复核](analysis/model/Replay.html) · [算力与带宽预算](analysis/model/roof_zero_1214.html) · [流水参数实验室](analysis/model/CPU_Lab.html) · [双向 80% 方案筛选](analysis/model/Compare.html) · [初版时间预算](analysis/model/P50.html) |
| 历史负载与 P90 对照 | [均衡、P50 与 P90](analysis/archive/EP32.html) · [高偏载下的最慢卡](analysis/archive/P90_NATIVE_1213.html) · [同步优化前后](analysis/archive/P90-167709c.html) · [后续版本的尾段变化](analysis/archive/P90-1ed1355.html) |

## P50corr 全量路由回放

**[下载离线交互图](https://github.com/wanhaozhang/flexbal-benchmark/raw/refs/heads/main/replay/P50_replay.html)** · [独立 CPU 脚本](replay/replay.py) · [复现说明与数据字段](replay/README.md) · [负载构造与校准](docs/P50-corr.md) · [旧版抽样图](docs/P50_MoonEP.html)

下载后用浏览器打开 `P50_replay.html`，或直接双击仓库里的 `replay/P50_replay.html`。页面内嵌全部 131,072 个 token 的 Top8 和物理路由，无需联网或连接 NPU。

在「逐 token 查询」对比 R0 的 token 1698 和 1699。两者都选中了 E145，前者由 R5 的槽 8 执行，后者由 R12 的槽 8 执行。点击执行卡可反查副本及来源。在「Token 分布与槽位」可以看到，13.02% 的路由换了执行卡，涉及 67.97% 的 token。

在仓库根目录运行下列命令可生成同一份 HTML、逻辑与物理 ID、专家分布和来源配额。追加 `--csv` 可导出全部 1,048,576 条路由。输出目录需为空或尚未创建。

~~~bash
python -m pip install numpy==2.5.5
python replay/replay.py --out p50_output
~~~

回放使用与 `p50corr-on` 相同的冻结输入。真实日志提供专家计数，脚本合成逐 token Top8，按比例配额重建执行位置，并校验路由哈希、计划摘要和 32 卡实测槽位。设备未逐条转储物理 ID。耗时和 MFU 需在 NPU 上测量。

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
