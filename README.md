# FlexBal Benchmark

用于对比 MegaMoE W8A8 在 EP32、200B 规格单层训练中的负载均衡收益。每次回放相同的路由、权重和激活，在 32 卡上分别测完整前反向 Event 和主核 MFU。

**先读 [运行指南](START_HERE.md) 和 [实验设计](PLAN.md)。** [逐帧统计](docs/frames.csv) 列出了 22 个场景、34 帧的专家峰值、副本数、迁移比例和 CPU 估算的通信量。

| 参数 | 设置 |
|---|---|
| 并行与输入 | 4 节点 × 8 卡，EP32，每卡 4096 个 Token |
| 模型 | H3584，FFN1792，256 个路由专家，Top8，每卡原属 8 个，另有一个同宽共享专家 |
| 计算 | MXFP8 W8A8，BF16 主权重与梯度，SwiGLU |
| 对照 | Native 关闭 FlexBal，Fixed 固定归属，ON 允许迁移 |
| 采样 | 先做精度检查，预热 5 次，正式采样 30 次，逐轮取最慢卡 |
| 基线源码 | DeepEP `6cbf520029e5b89ca2a09281178bb6ca3ca71b12`，单独管理 |

## 从干净克隆复现

在仓库根目录执行。CPU 路由重建和分配检查不需要 NPU、训练原始文件或 DeepEP。

```bash
python -m pip install -r requirements.txt
python -B generate.py
python -B verify.py --rebuild
python -B run.py list
```

仓库用 [cases.json](cases.json) 保存投影后的 E256 行数、采样种子与预期路由 SHA256。生成器逐条校验哈希，调用时要求目标目录不存在。已有 reference/ 时，跳过 generate.py，直接运行 verify.py --rebuild。源数据为盘古训练采集的专家计数，来源卡及 Token 共选关系由脚本重构。测试可以衡量单层回放收益，无法直接推算整网吞吐提升。

## 如何选第一组实验

| 问题 | 需要比较的场景 |
|---|---|
| 旧版基线是否回退 | balanced、p50、p90 |
| 同样卡间负载，专家更集中会怎样 | p90、peak90，再用另一条记录 hot90 复核 |
| 来源聚集会拖慢通信吗 | p90、random90、cluster90 |
| 负载随迭代变化时还有效吗 | early、late、shift，每组 5 帧轮换 |
| 结果能否覆盖其他样本 | h50、h90、p99 |

在本地配置独立的 repo/ 和 lab.local.json 后，先运行 `python -B run.py p90-on --probe` 检查环境。正式单作业用 `python -B run.py p90-on`，同版本补测 p90-fixed 和 p90-native。执行 `python -B analyze.py` 查看 results/ 下同配置的加速比、每帧时间和梯度差异。仅 CPU 校验或无卡探针通过不代表设备精度和性能已验证。

## 维护约定

- 用 Git 标签冻结可复现的版本。修改用例时一起审查 [场景清单](docs/manifest.csv)、帧统计、种子与预期哈希。不同版本的同名场景先比路由哈希。
- 对比结果按算子提交、wheel、节点顺序、路由、分配、镜像、容量和脚本哈希分组。完整 Event 用于评估实际收益，Timer 用于定位流水瓶颈。
- 私有实验环境、SSH 密钥、原始采集、源码 bundle、生成的路由与实验输出仅留在本地或实验室 Share。提交前检查 git diff --cached。
