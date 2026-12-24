# Source-rank hotspot 与 P50-corr EP32 4K/8K 实测（2026-12-25）

## 版本与构建

- DeepEP：`feature/megamoe-flexbal-w8a8` HEAD `7938f7cc8c84403e25505b66da6b00aa8521fbf1`（tree `7bd6fa66ddb17b357aefd4cb7da05d335977e2dd`），CANN 9.2.1、torch `2.10.0+cpu`、torch_npu `2.10.0.post7`、`flexbal_train`、Timer OFF、UDMA ON。
- wheel：`ascend_deepep-0.1.0.dev5-cp312-cp312-linux_aarch64.whl`，SHA256 `c1f4853000d686cfb6eeb10b733db77933c2b1be5e02acbfa33f0ca0938a35d7`；native proof SHA256 `8a01640d561dc8b1bb07d917053fa0250f948e4a08d36618432fe1c7c593ac90`（`api_protocol=16`、`w8a8_balance_protocol=5`）。
- 构建说明：`7938f7c` 尚未包含同事 `scripts/probe_torch.py` stdout 分离修复；默认环境构建时 CANN 日志污染 CMake inline torch 探测，导致 `cmake/Direct.cmake:13 find_package(Torch)` 找不到 `FindTorch.cmake`。在隔离构建目录使用既有成功构建环境（`PYTHONPATH` 含 CANN site-packages、设置 `ASCEND_PROCESS_LOG_PATH`、`HOME=/tmp`、不挂载 driver）可让探测 stdout 干净，未修改 DeepEP 源码。
- benchmark：远端 `main` `0a726aec248bc151089602a7f57fdea2d2dbf58`；本分支基于其上的修复 commit `1e16608118ff40459caaac88cb2051138d94cdfc`，并新增本结果文档/JSON。

## `e7343b6` source-rank hotspot 生成器审校与修复

原 `source_hotspot.py` 的核心行重排算法正确：保留 shape、`int32` dtype、每行 Top8 去重与槽位顺序、完整 TopK 行多重集、全局专家直方图和每 source rank 行数；固定 seed 可复现。真实路由上复现：
- 4K：`dev_p50_corr.npy`（`6f80711c...`）→ `3b41e3171b1eed7638f2e36293626e469dda9c13c09a039d2f4373a41bf0e9c1`
- 8K：`p50_8k.npy`（`62ab5610...`）→ `c4e6032d92426bda0fba5a6fbc64da0b76705c5738403a48da9f9a2156a77480`

与原 EP8 fixture 哈希逐字节一致。修复了四类缺陷：

1. 空/越界/不存在于路由的 `--hot-experts` 会静默退化为全局打散或报晦涩 IndexError；现在校验热点专家非空且位于 `[0,255]`，且至少一行命中，否则报错。
2. 输入校验缺失（float/bool 静默转 int32、负 ID/≥256、死代码 2D 分支）；现在严格要求三维 `[32, M, 8]`、整数 dtype、ID 范围 `[0,255]`、每行 8 个互不重复专家，并明确拒绝 `.npz`。
3. `hot_rows_by_source_rank` 实际统计的是热点专家条目数（TopK slots）而非 token 行数；现改为正确统计包含热点专家的 token 行数，并新增 `hot_expert_entries_by_source_rank`/`hot_expert_entries_peak` 保留旧口径，以及 `hot_rows_total/cold_rows_total/hot_rank_mean`。
4. CLI 只校验全局直方图，未校验完整 TopK 行多重集；现在同时校验行多重集（含槽位顺序），并新增 `test_source_hotspot.py` 覆盖 4K/8K、确定性、不变量、校验、CLI。`python -B -m unittest -v test_source_hotspot test_protocol` 20 tests OK。

## 测量口径与机器

- 节点：`lab11-3/5/7/8`（4 机 × 8 卡，EP32）。lab12 当时被 Item 23 `megamoe256` 压测和外部任务占用，按让卡纪律避开；上机前后均检查 `8/8 OK`、0 NPU PID、0 fuser、`/proc/uda/udevice` 无他人标记、8/8 链路 UP。
- 协议：200B 单层，M=4096/8192，H=3584，F=1792，E=256，Top8 + 1 共享专家；`flexbal_train`，device MoonEP proportional，FP32 TopK 权重，BF16 master，BF16 路由/共享 GMM1 保存，FP32 dW，clamp 10，scale 2.5，五段 UDMA，Timer OFF，5 预热 + 30 轮。
- 主指标：`torch_npu.profiler` 设备事件 `dur` 中 `mega_moe_w8a8_training_forward` / `mega_moe_w8a8_backward`（device barrier 对齐），主核 dur = 前反向内核 P50；同轮同 rank 先相加/取 max 再统计，P50/P95。MFU 按每卡 W8A8 FP8 峰值 864 TFLOP/s 计，含共享专家：4K 理想前向 1.644167 ms，8K 3.288334 ms，反向 ×2，配对 ×3。
- 同时记录 Event（完整前反向 Event，含 cooldown 2 ms）与 Wall time（前向后 `fe.synchronize()`/反向后 `be.synchronize()` 的主机墙钟，不含 cooldown barrier）；精度为独立参考逐位 256/256、未拆分 dW 512 项相对 L2 ≤ 2%、RRMSE（`max_rrmse`）。
- 容量采用最新 DeepEP 默认策略：4K 37,888，8K 75,520。

## 路由来源

- 4K P50：`/mnt/share/z00956592/bf16-w8a8-sync-1224/routes/dev_p50_corr.npy`（SHA `6f80711c...`）。
- 8K P50：flexbal-benchmark 无 8K P50 文件；共享盘冻结文件 `p50_8k.npz`（SHA `b184fea8...`）展开 `routes` 得 `p50_8k.npy`（SHA `62ab5610...`，`[32,8192,8]`）。已验证它恰好是 `dev_p50_corr.npy` 沿 token 轴重复两次（`p50_8k[:, :4096] == p50_8k[:, 4096:] == dev_p50_corr`），对应 DeepEP `a414954` 所称 “EP32 repeated P50-corr 8K”；**不是独立真实 8K P50 采集**，此处明确标注为重复口径。
- Hotspot 4K/8K：修复后 `source_hotspot.py`，`--input` 上述对应 P50 路由，`--hot-experts 0..7 --seed 20261224`，输出 SHA 分别为 `3b41e317...` / `c4e6032d...`。

## 实测结果

精度：四组均 **PASS**，256/256 逐位一致，`max_rrmse = 0.0`，512 项未拆分 dW 全部 ≤ 2%，输出全有限，放置与 CPU oracle 一致，`min_kernel_gap_us > 5.5 ms`、`kernel_gaps_below_2ms = 0`。四组 forward/backward masks 为 31/15，transport flags 为 15607/2732815，逐位输出与放置摘要一致。

| 场景 | 主核 F P50/P95 (MFU) | 主核 B P50/P95 (MFU) | 主核 F+B P50/P95 (MFU) | Event F+B P50/P95 (MFU) | Wall F+B P50/P95 | capacity / replicas / peak |
|---|---:|---:|---:|---:|---:|---:|
| 4K P50 | 1.9621 / 1.9716 ms (83.79%) | 4.2822 / 4.3603 ms (76.79%) | 6.2367 / 6.3112 ms (79.09%) | 10.5569 / 10.6778 ms (46.72%) | 10.8047 / 10.9293 ms | 37,888 / 28 / 32,928 |
| 4K hotspot | 1.9522 / 1.9697 ms (84.22%) | 4.2982 / 4.3942 ms (76.51%) | 6.2434 / 6.3302 ms (79.00%) | 10.6983 / 10.9693 ms (46.11%) | 10.9896 / 11.2400 ms | 37,888 / 28 / 32,928 |
| 8K P50 | 3.7774 / 3.8375 ms (87.05%) | 8.4794 / 8.8492 ms (77.56%) | 12.2196 / 12.5811 ms (80.73%) | 16.1929 / 16.4305 ms (60.92%) | 16.4476 / 16.6487 ms | 75,520 / 33 / 65,536 |
| 8K hotspot | 3.8411 / 3.8605 ms (85.61%) | 8.6649 / 8.7987 ms (75.90%) | 12.4841 / 12.6045 ms (79.02%) | 16.6055 / 16.9047 ms (59.41%) | 16.8091 / 17.0984 ms | 75,520 / 33 / 65,536 |

Event 分项 P50（F/B/F+B）与 Wall 分项 P50 见 `docs/source-hotspot-w8a8-261225.json`。热点相对同 token 数 P50：4K 主核 F −0.50%、B +0.37%、F+B +0.11%，Event F+B +1.34%；8K 主核 F +1.69%、B +2.19%、F+B +2.16%，Event F+B +2.55%。

## 负载偏斜统计（CPU oracle，已与设备计划逐项核对）

| 场景 | hot rows/source-rank peak / mean / peak÷mean | hot entries peak | peer matrix max / mean / max÷mean | cross-node fraction | max cross-node ingress rows |
|---|---:|---:|---:|---:|---:|
| 4K P50 | 1,266 / 1,059.625 / 1.195 | 1,429 | 1,363 / 1,024 / 1.331 | 74.87% | 197,256 |
| 4K hotspot | 4,096 / 1,059.625 / 3.866 | 4,593 | 4,004 / 1,024 / 3.910 | 72.78% | 195,413 |
| 8K P50 | 2,532 / 2,119.25 / 1.195 | 2,858 | 2,728 / 2,048 / 1.332 | 74.87% | 394,540 |
| 8K hotspot | 8,192 / 2,119.25 / 3.866 | 9,168 | 7,954 / 2,048 / 3.884 | 72.78% | 391,011 |

Hotspot 保持全局专家直方图不变，因此容量/副本/接收峰值不变；source-rank 热点行峰值为 P50 的 3.87×，peer 最大行负载约 3.9×（P50 为 1.33×）。完整逐 rank 数据、plan digest、事件/墙壁钟样本见 `results/summary-4scenarios.json` 与运行目录。
