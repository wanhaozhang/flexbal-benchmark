# EP32 200B · FlexBal W8A8 基准 V2.3

独立目录，供本机 Windows PowerShell 控制实验室四节点。V1 输入、入口和服务器上的旧结果保持原样。当前适配基线为独立的 repo，提交 1ed1355c85bf2b015b336ca80ee14458c4a524cf。测试规格为 EP32，每卡 M4096，H3584，FFN1792，256 个路由专家，Top8，8 个本地专家，1 个同宽共享专家。主权重和梯度 BF16，路由权重 BF16 舍入，2D MXFP8，SwiGLU，limit 0，scale 1，UDMA mask 31。

**验收边界** 本版已用 CPU 复核 15,200 条采集、原 112 帧回放及校准 P50、驱动适配和统计反例，尚未运行 NPU。原 V2 的无设备预检不能代替本版上机。先看 [V2.1 协议](docs/V2.1.md)、[112 帧指标](docs/topology.csv) 和 [模型与投影](PLAN.md)。

## 1. 环境与快速检查

控制端使用 Python 3.12+、NumPy、Git、OpenSSH。首次克隆后，在仓库根目录运行以下命令。原始训练日志和 V1 均不参与日常重建。

```powershell
python -m pip install -r requirements.txt
python -B generate.py
python -B verify.py --rebuild
python -B -m unittest -v test_protocol
python -B run.py list
```

已有 `reference/` 时跳过 `generate.py`。若尚无 `calibrated/`，先单独运行 `python -B p50_corr.py`，再做验证。新版只重排原 P50 整行 Top8，详见[校准说明](docs/P50-corr.md)。`verify.py --rebuild` 在临时目录校验已安装的数据，不占设备。只有最终验收才需要 `extras.py`。

四机运行要求本地 repo/ 下有兼容的独立 DeepEP Git 仓库（基线提交见上方）。有访问权限时可执行以下两条命令，仅用于首次建立独立算子目录。

~~~powershell
git clone --branch feature/megamoe-flexbal-w8a8 git@github.com:wanhaozhang/DeepEP.git repo
git -C repo checkout --detach 1ed1355c85bf2b015b336ca80ee14458c4a524cf
~~~

请先核对 git -C repo rev-parse HEAD，再执行 python -B verify.py 确认适配器与源码匹配。无源码时仅做数据与分配测试。不要把算子仓库、bundle 或实验数据提交到这里。

复制 lab.example.json 为 lab.local.json 并在本地配置。user、group 是 SSH 用户和共享组 GID。ssh_host 和 data_host 使用 {node} 作为节点编号占位，interface 是通信网卡。ROOT 指向新作业共享目录，CACHE 为可只读复用的已编译版本，BASE 为带 build/candidate.sh、build/precompile-native.py 与 build-dependencies.sha256 的构建模板，REF 为配套依赖，IMAGE 为四机同一 Docker 镜像的 sha256 ID。未命中已有版本时会在 ROOT 里构建。镜像、构建环境与密钥由实验室另行提供。

## 2. 首次运行

与占用设备的会话协调好时间，确认本人在场，按当天用机安排执行。以下每行独立执行。预检不会挂载设备；正式作业会检查四台共 32 卡，冲突时让出。每个容器硬超时 600 秒。Ctrl+C 会通知本次作业退出。没有自动抢卡、队列、后台重试或终止无关进程的代码。

```powershell
python -B run.py status
python -B run.py p50corr-on --nodes 1256 --probe
```

## 3. 日常只跑一条，按需补第二条

原 `p50-on` 保留为均摊来源对照。日常选 `p50corr-on`，只需跑这一条。在本仓库根目录运行。首先核实 `git -C repo status -sb` 和 `git -C repo rev-parse HEAD`。在未改动基线上执行一次下方命令，保存打印的结果目录名。每次只改 `repo/` 中一项算子逻辑，再执行一次同样命令。

~~~powershell
python -B run.py p50corr-on --nodes 1256
~~~

先验精度，再预热 5 次、采样 30 次。直接运行、`plan.py` 打印的命令、预检、Timer 和同场景的 Fixed 均默认使用 78,080。`run.py list` 里的 minimum 57,088 为 P50 最小容量。显式 `--capacity 57088` 只用于复查旧口径，不能与新基线混比。新旧协议的哈希也不同，切换到本版本后请重新留基线。

两次正式作业都通过后，把下面两个路径替换为实际目录，顺序为基线、候选。

~~~powershell
python -B compare_on.py results/基线目录名 results/候选目录名
~~~

`delta us` 为候选减基线，负值表示更快。先看 `kernel_ms complete` 的 P50 和 MFU（80% 对应 6.166 ms），再检查 `event_ms complete` 的 P50、P95，最后用 F、B 分项和独立 Timer 定位。脚本要求同场景、配置、驱动、容量、协议、镜像、节点顺序、物理布局、计划摘要和 32 × 8 输出哈希相同，逐份检查运行时 wheel 凭据。允许算子提交、源码树和 wheel 改变。相同 wheel 仅作波动参考。如有意改变数值、Planner 或驱动，需独立审查，不能直接套用纯流水对比。

仅当准备保留改动或要检查小槽时，按需再跑 `python -B run.py p90-on --nodes 1256`。只与对应 P90 基线比较。`python -B plan.py` 只打印 P50，`--suite check` 同时列出 P90。

代码冻结后，执行 `python -B extras.py` 准备 48 个固定样本，已有 `extensions/` 则跳过。`python -B plan.py --suite panel --batch 1` 打印首批两个样本。按[最终验收说明](docs/V2.1.md)分批完成，保留同一提交、节点顺序、容量和 wheel。

## 4. 查看结果和打点

每个作业有独立的 results/时间-场景-随机号/ 目录。job.json 记录服务器 folder，source_lock.json 记录源码和输入。无卡探针只有 probe 日志，无性能。设备精度成功后才计时，检查 checks.json、report.json 和 summary.json。完整 32 rank 的 profiler 保存在服务器对应 folder/out/。analyze.py 从已通过的原始报告重新计算，按代码、wheel、路由、元数据、节点顺序、容量、镜像和脚本哈希分组，跳过预检、Timer、失败和未完成作业。

- 日常执行 `python -B analyze.py`，查看 `results/performance.csv`。单独 ON 作业没有 block，出现在 exclusions.csv 仅表示不参与跨模式配对，合格的性能数据仍会保留。
- 最终验收时先查看 exclusions.csv，再看 blocks.csv 中同组原始时间。comparisons.csv 按完整组汇总，Fixed 到 ON 衡量重分配净收益，Native 到 ON 衡量整体接入。weighted.csv 仅在 48 个分层案例齐全且配置一致时输出加权结果。
- dw_errors.csv 和 cross_mode_hashes.csv 用于定位未拆分梯度差异与跨模式输出哈希差异。

静态 ON 场景可以再做一次独立 Timer 采集，须使用同一份源码、相同输入、拓扑和容量，提供已通过的性能作业目录名。动态场景禁用 Timer，以免误把第 0 帧当成整个序列。以下命令里的名称请替换成实际 results 子目录名。

```powershell
python -B run.py p50corr-on --nodes 1256 --timer 已通过的性能目录名
python -B fetch_traces.py 打点目录名
```

导出 forward.json.gz、backward.json.gz、trace_stages.csv、trace_ranks.csv。各卡时间原点独立，不能直接比较跨卡绝对时刻。Timer 检查设备入口、打点前后输出哈希、分配摘要及 32 卡文件。Timer 不用于正式 MFU。

## 5. 优化代码

只改本目录 repo。使用 git -C repo status -sb 确认基线，新增文件先加入本仓库索引。构建对已跟踪改动用私有索引做 Git 快照，核对 commit、source_tree 和 wheel 校验凭据。变更 Planner 时先独立更新参考模型并复核设备分配；驱动接口漂移时适配器会报错。不要通过跳过门禁获取性能数字。保留冻结的 V2 目录作为版本对照。每次修改本仓库后按第一节重跑 CPU 验证。
