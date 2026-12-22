# VLM15-S18 · 200B EP32 整网角色回放

用一帧测试大物理专家和副本梯度归主对流水的影响。15 和 18 分别代表整网 Timer 的 step 与 slot。slot 是采集编号，未确认为第 18 层。场景代号 `vlm15_s18`。适用于 FP32 dW 的 FlexBal ON。原 P50-corr 保留为历史对照。

## 直接上机

在 benchmark 根目录运行。已生成的包内有 `vlm15/out`，可跳过第一行。只需 Python 3.11+ 和 NumPy，冻结文件在 NumPy 2.4.6 上生成。若平台复现哈希不同，优先用包内原文件，不改哈希。

```bash
python vlm15/build_case.py
```

把 out 下的 routes、meta 和 summary.json 放到四机共享的独立目录。以下在已配置原版 DeepEP P50 测试的 Linux 控制端执行，DEEP_EP 指向 DeepEP 源码，P50_LAB 指向**当前候选**的 P50 环境配置，NODES 为按 rank 排序的四个节点名。使用已构建的 flexbal_train wheel 和对应的主机脚本。验证过的协议版本为 838547e。实际 kernel 和 wheel 由 P50_LAB 指定。旧版 fc1a049 的配置不能当作新版 838547e 的配置使用。

```bash
set -eu
: "${DEEP_EP:?}" "${P50_LAB:?}" "${NODES:?}"
DATA=/mnt/share/z00956592/bench/vlm15_s18_19efb4d5
mkdir -p "$(dirname "$DATA")"
mkdir "$DATA"
cp -r vlm15/out/. "$DATA/"
CTRL=$(mktemp -d)/vlm15
python vlm15/stage.py --p50 "$DEEP_EP/experiments/megamoe/scripts/p50" \
  --config "$P50_LAB" --remote-dir "$DATA" --out "$CTRL"
export P50_CONFIG="$CTRL/vlm15.local.json"
python "$CTRL/controller.py" --nodes "$NODES" --model 200b --probe --probe-kind perf
python "$CTRL/controller.py" --nodes "$NODES" --model 200b --production-policy --perf-only
```

首次复制后复用 DATA，后续改版从 CTRL 这行重新执行，确认 P50_LAB 已指向新 wheel。只对通过精度、性能和释放检查的本场景结果使用普通 Timer。将下方 RUN_ID 设为上述性能轮的完整 ID，使用同一控制器和节点。

```bash
python "$CTRL/controller.py" --timer-only --reference "${RUN_ID:?}"
```

stage.py 只生成独立控制器和配置。它保留工作负载双哈希、物理分配、设备健康、精度、工作区及 Timer 对照校验，识别不兼容的源码时停止。输出 ID 带 vlm15-s18。原 P50 控制器不会接受本场景哈希。不要直接覆盖 P50 的文件。若本地启动器写死原 P50 名称或哈希，改用上述入口。服务器需要与原 P50 一致的账号、容器及设备访问条件。

## 这一帧测什么

| CPU 回放 | P50-corr | VLM15-S18 |
|---|---:|---:|
| 初始 rank 峰值 / 均值 | 1.742× | 1.968× |
| 初始 rank CV | 30.35% | 41.11% |
| 低于专家均值 20% 的专家比例 | 1.56% | 42.97% |
| 最大逻辑专家行数 | 19,458 | 46,387 |
| 最大物理专家行数 | 15,621 | 24,433 |
| 副本 / 跨机副本 | 28 / 22 | 28 / 21 |
| 归主卡 / 既接副本又归主 | 14 / 9 | 15 / 10 |
| 迁移行数占比 | 13.02% | 17.94% |
| MoonEP 后最大接收行数 | 32,928 | 32,983 |

单卡 M4096，H3584，F1792，256 专家，Top8，一个融合共享专家。主场景沿用 fp32_bf16_replay、FP32 路由和 dW、clamp 10、scaling 2.5、Slot 0、五段 UDMA 和容量 37888。这个容量针对均衡后，无法装下初始峰值 64487，禁止照搬到 Native 或 Fixed。

每轮先用同一 VLM15-S18 输入比较当前基线和候选。Timer OFF 热身 5 次、采样 30 次，主核和完整 Event 分开看，同卡同轮配对再取 32 卡最大，报告 P50、P95 和 MFU。精度检查包括 256 项逐位、未拆分 dW 相对 L2 ≤ 2% 和 CPU 分配对照。定位时检查大物理专家的 dW1 就绪、双角色卡 AIV0 归主和 dX 回传。关键修改回测旧 P50-corr，不能跨负载算版本加速比。

## 证据范围和复现

- 实测来自 256 卡作业 3c8d9642。使用 Step 15 / Slot 18 的 card_roles_256 表。每个 rank 编码为 2 × 接收副本数 + 是否归主。对 8 组的角色直方图求两两 L1 距离，距其余组总和最小的是 EP0。只取这一组做回放。目标为 5 张仅归主、10 张双角色、16 张仅接一个副本和 1 张仅接两个副本。角色来自 Timer 派生表，无法确定原始副本具体专家和 peer。
- 负载监控与 Timer 异步。用 EP0 在 S10、S20 的 19 行热图，行内排序后逐分位取中位，再取两个样本的平均值作为每卡最热专家的倍率先验。热图是压缩展示，解释成专家峰值是建模假设。相邻采样的低负载比例 60.2% / 29.3% 仅用于软约束，同角色内用附近两步的聚合负载排序。没有将聚合卡总量视作某一层实测。
- 余下七个专家使用截断对数正态先验。离线搜索 32768 份候选，经 CPU Planner 重排和复核，25 份逐卡角色完全相符。按低负载占比接近两步中点、卡间峰均比和迁移比例接近匹配集合中位数选出一份。没有用 kernel 时间挑选。profile.json 冻结了 256 个逻辑计数。原始导出可用 `python vlm15/fit.py CARD_ROLES.csv history_load_balance.json NEW.json` 独立重拟合。
- 逐 token Top8、源 rank 相关性、顺序、权重和激活属于合成输入。复用 P50-corr 的来源偏好和局部相关算法。不是原训练 trace，也不能从该点外推 50 步整网收益。S10–20 路由偏斜大，不代表 S40 稳态。
- 生成物见 out/summary.json 和 out/meta/vlm15_s18.npz。后者含 global_counts、source_counts、allocation_cpu、peer_rows_off、peer_rows_on_cpu。CPU 检查运行 `python vlm15/check.py`（默认读取 staged 子目录）或传入 stage.py 创建的目录。检查使用独立 DeepEP placement.py 和模拟设备报告，不包含 NPU 实测。
