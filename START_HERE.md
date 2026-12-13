# EP32 200B · FlexBal W8A8 基准 V2.1

独立目录，供本机 Windows PowerShell 控制实验室四节点。V1 输入、入口和服务器上的旧结果保持原样。当前适配基线为独立的 repo，提交 9088e83ff6f33a789b0c1870ae74255068fab7d5。测试规格为 EP32，每卡 M4096，H3584，FFN1792，256 个路由专家，Top8，8 个本地专家，1 个同宽共享专家。主权重和梯度 BF16，路由权重 BF16 舍入，2D MXFP8，SwiGLU，limit 0，scale 1，UDMA mask 31。

**验收边界** 本版已用 CPU 复核 15,200 条采集、112 帧回放、驱动适配和统计反例，尚未运行 NPU。原 V2 的无设备预检不能代替本版上机。先看 [V2.1 协议](docs/V2.1.md)、[112 帧指标](docs/topology.csv) 和 [模型与投影](PLAN.md)。

## 1. 环境与快速检查

控制端使用 Python 3.12+、NumPy、Git、OpenSSH。首次克隆后，在仓库根目录运行以下命令。原始训练日志和 V1 均不参与日常重建。

```powershell
python -m pip install -r requirements.txt
python -B generate.py
python -B extras.py
python -B verify.py --rebuild
python -B -m unittest -v test_protocol
python -B run.py list
```

生成器保留已有 reference/ 和 extensions/，已有输入时跳过对应生成步骤。要同时启用 12 个外部对照，首次生成时改用 python -B extras.py --archive /path/to/FlexBal_EP32_78_inputs.zip。使用 verify.py --rebuild 在临时目录复核。可选脚本 init_inputs.py 用于从本机同级目录的原始日志及 V1 复核投影，生成的 capture.json 不入库。

四机运行要求本地 repo/ 下有兼容的独立 DeepEP Git 仓库（基线提交见上方）。有访问权限时可执行以下两条命令，仅用于首次建立独立算子目录。

~~~powershell
git clone --branch feature/megamoe-flexbal-w8a8 git@github.com:wanhaozhang/DeepEP.git repo
git -C repo checkout --detach 9088e83ff6f33a789b0c1870ae74255068fab7d5
~~~

请先核对 git -C repo rev-parse HEAD，再执行 python -B verify.py 确认适配器与源码匹配。无源码时仅做数据与分配测试。不要把算子仓库、bundle 或实验数据提交到这里。

复制 lab.example.json 为 lab.local.json 并在本地配置。user、group 是 SSH 用户和共享组 GID。ssh_host 和 data_host 使用 {node} 作为节点编号占位，interface 是通信网卡。ROOT 指向新作业共享目录，CACHE 为可只读复用的已编译版本，BASE 为带 build/candidate.sh、build/precompile-native.py 与 build-dependencies.sha256 的构建模板，REF 为配套依赖，IMAGE 为四机同一 Docker 镜像的 sha256 ID。未命中已有版本时会在 ROOT 里构建。镜像、构建环境与密钥由实验室另行提供。

## 2. 首次运行

与占用设备的会话协调好时间，确认本人在场，按当天用机安排执行。以下每行独立执行。预检不会挂载设备；正式作业会检查四台共 32 卡，冲突时让出。每个容器硬超时 600 秒。Ctrl+C 会通知本次作业退出。没有自动抢卡、队列、后台重试或终止无关进程的代码。

```powershell
python -B run.py status
python -B run.py p90-on --nodes 1256 --probe
```

运行下面的命令会打印三组轮换顺序的 P90 对照和一个同容量 balanced-on。保存该次生成的命令，按顺序逐行执行，每次确认设备已释放再执行下一行。运行前先协调其他会话。一次失败就保留该组记录，重测用新的组号。

~~~powershell
python -B plan.py --nodes 1256
~~~

例如第一组如下，示例组号仅使用一次。三条命令后可直接分析首组。单独执行 python -B run.py p90-on 也可查看 MFU，但不会参与收益统计。

~~~powershell
python -B run.py p90-native --nodes 1256 --capacity 78080 --block-id p90-a1 --order "native,fixed,on"
python -B run.py p90-fixed  --nodes 1256 --capacity 78080 --block-id p90-a1 --order "native,fixed,on"
python -B run.py p90-on     --nodes 1256 --capacity 78080 --block-id p90-a1 --order "native,fixed,on"
python -B analyze.py
~~~

## 3. 如何挑场景

将别名和模式用短横线连接，每个别名都支持 native、fixed、on。示例为 python -B run.py peak90-on --nodes 1256。默认采用每个场景的 256 行对齐安全容量，三种模式一致。若要隔离固定容量影响可在同组所有命令后加 --capacity 98816，这是原 22 场景最大对齐容量，部分扩展输入需要更大容量；需另行验证设备内存。保留默认结果，两个容量分开统计。

| 别名 | 用途 |
|---|---|
| balanced、p50、p90 | 与 V1 同 SHA256 的基础回归 |
| below、above、light | 1.15 阈值两侧和约 1.30 倍轻偏载 |
| p99、h50、h90 | 尾部和保留记录 |
| node50、hot90 | 来自其他原始记录的近似匹配对照 |
| peak50、peak90 | 逐卡总量不变，强化单专家热点 |
| slice50、slice90 | 取 E256 专家切片再归一化 |
| random50、random90 | Top8 行在来源卡间随机重排 |
| cluster50、cluster90 | 同一组 Top8 行在来源卡间聚集 |
| early、late、shift | 五帧动态轮换，逐帧验收，30 次正式采样中各帧 6 次 |

看物理槽峰值优先比较 p90 与 hot90，通信压力看 local90 与 rotate90，梯度归主看 maxout。原 V2 可比较 p90、peak90、random90、cluster90。四者每卡总量相同，默认容量都是 78080。peak90 的最热专家为 36942 行，原 P90 为 26841 行。其余三者的专家计数和 Top8 行集合完全相同，CPU 预计 ON 最忙跨节点卡对分别为 1029、1109、4740 行。这些为任务行数，不能直接折算为真实带宽或耗时。

## 4. 查看结果和打点

每个作业有独立的 results/时间-场景-随机号/ 目录。job.json 记录服务器 folder，source_lock.json 记录源码和输入。无卡探针只有 probe 日志，无性能。设备精度成功后才计时，检查 checks.json、report.json 和 summary.json。完整 32 rank 的 profiler 保存在服务器对应 folder/out/。analyze.py 从已通过的原始报告重新计算，按代码、wheel、路由、元数据、节点顺序、容量、镜像和脚本哈希分组，跳过预检、Timer、失败和未完成作业。

- performance.csv 含前向、反向、配对的完整 Event 与主核时间、MFU、每帧及每轮最慢卡。
- 先查看 exclusions.csv，再看 blocks.csv 中同组原始时间。comparisons.csv 按完整组汇总，Fixed 到 ON 衡量重分配净收益，Native 到 ON 衡量整体接入。weighted.csv 仅在 48 个分层案例齐全且配置一致时输出加权结果。
- dw_errors.csv 和 cross_mode_hashes.csv 用于定位未拆分梯度差异与跨模式输出哈希差异。

静态 ON 场景可以再做一次独立 Timer 采集，须使用同一份源码、相同输入、拓扑和容量，提供已通过的性能作业目录名。动态场景禁用 Timer，以免误把第 0 帧当成整个序列。以下命令里的名称请替换成实际 results 子目录名。

```powershell
python -B run.py peak90-on --nodes 1256 --timer <已通过的性能目录名>
python -B fetch_traces.py <打点目录名>
```

导出 forward.json.gz、backward.json.gz、trace_stages.csv、trace_ranks.csv。各卡时间原点独立，不能直接比较跨卡绝对时刻。Timer 检查设备入口、打点前后输出哈希、分配摘要及 32 卡文件。Timer 不用于正式 MFU。

## 5. 优化代码

只改本目录 repo。使用 git -C repo status -sb 确认基线，新增文件先加入本仓库索引。构建对已跟踪改动用私有索引做 Git 快照，核对 commit、source_tree 和 wheel 校验凭据。变更 Planner 时先独立更新参考模型并复核设备分配；驱动接口漂移时适配器会报错。不要通过跳过门禁获取性能数字。保留冻结的 V2 目录作为版本对照。每次修改本仓库后按第一节重跑 CPU 验证。
