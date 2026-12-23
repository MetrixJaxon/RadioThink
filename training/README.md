# 训练程序、检查点快照范围与集群环境说明

## 1. 训练链路总览

| 阶段 | 程序位置 | 产出内容 |
| :--- | :--- | :--- |
| 信号清洗与切窗 | `dsp/src` | 盲 RMS 归一化、段级去重切窗、多域信号处理与验证程序 |
| `RadioMind` 预训练 | `radiomind/src/stage1_train_full_encoder_16gpu.py` | 12 层射频编码器预训练（最终冻结推理编码器导出为 `../model/runtime/encoder.pt`） |
| `RadioBridge` 共享对齐 | `alignment/src` | 跨模态投影器与共享 LoRA 对齐训练（共享推理权重导出为 `../model/runtime/grpo.pt`） |
| 分任务监督微调（SFT） | `../model/src/fit3.py` 与 `fit4.py` | 任务 LoRA、物理证据投影、数值读出头与开发集最优权重（`t{3,4}_lora*` 等） |
| `RadioThink` 主动策略学习 | `../model/src/rollout.py`、`grpo41.py`、`roll_core.py` | 冻结读出主干上的末层前馈策略分支、代价惩罚 GRPO 训练与开发集阈值（`t{3,4}_grpo*`） |
| 在线推理与批量评测 | `../model/src/live41.py`、`predict41.py`、`score41.py` | 原始 `[N, 2, 1024]` I/Q 在线推理、带来源摘要校验的批量预测与指标计算 |
| 结构与奖励消融 | `../experiments/ablations` | 多域支路屏蔽/重训、算子集合、代价惩罚项与策略结构消融源码及汇总索引 |

---

## 2. 训练种子与公开模型库快照覆盖范围

RadioMind 预训练语料包含七个公开射频数据源切分的 `32,498,390` 个非重叠 1024 点窗口（清洗后总复采样点 `33,426,159,861`，整窗覆盖 `33,278,351,360` 点；温度平方根平衡抽样 $\alpha=0.5$ 下预训练迭代读入 `100,663,296` 窗次）。

| 任务 | 监督初始种子 | 策略阶段种子 | 监督入选轮 / 总轮数 | 策略入选轮 / 总轮数 | Hugging Face 公开模型库路径 |
| :--- | ---: | ---: | :---: | :---: | :--- |
| **T3 主实验** | 4103 | 5203 | 3 / 3 | 5 / 5 | `weights/t3_lora4103/best.pt` → `weights/t3_grpo4103/best.pt` |
| **T3 配对复验** | 4407 | 5507 | 3 / 3 | 3 / 5 | `weights/t3_lora4407/best.pt` → `weights/t3_grpo4407/best.pt` |
| **T4 主实验** | 4231 | 5331 | 4 / 9 | 6 / 10 | `weights/t4_lora4231/best.pt` → `weights/t4_grpo4231/best.pt` |
| **T4 配对复验** | 4537 | 5637 | 5 / 9 | 6 / 10 | `weights/t4_lora4537/best.pt` → `weights/t4_grpo4537/best.pt` |

### 公开权重快照 vs. 114 项消融训练索引说明
- **已公开托管于 [`erskine/RadioThink`](https://huggingface.co/erskine/RadioThink)（约 `1.89 GB`，另配合外部固定的 `8.44 GB` 基座 `eye1patch/merlin`）**：
  - 共享组件：`runtime/encoder.pt`、`runtime/grpo.pt` 及 `upstream/v4/{guarded,refined}/weights/*/best.pt` 中的 **9 份物理可行性估计器权重**；
  - 完整 **24 份主工程密封任务权重**（T3 与 T4 各 12 份，含上表 **8 份主实验及复验 SFT/GRPO 权重**，以及 `frozen`、`head`、`pair`、`smallrf` / `RadioThink-Lite`、`small` 等 **16 份受控基线权重**），其 SHA-256 摘要全部登记于根目录 [`../RELEASE_MANIFEST.json`](../RELEASE_MANIFEST.json) 及 `../model/config/sealed{3,4}.json`。
- **训练索引 `../experiments/ablations/index.csv` 中的其余 106 项消融检查点**：
  - `index.csv` 共记录 114 项训练条目，其中 **8 项与上述主实验/复验 SFT 及 GRPO 权重共用（可通过 SHA-256 摘要直接对应到公开模型库）**；其余 **106 项重训/奖励消融中间检查点**为控制公开仓库体积未纳入本次 `1.89 GB` 模型快照，其全部双种子逐项评测分数已完整保存在 `../results/tables/01_核心消融.csv` 与 `../results/03_支路消融.csv`、`04_复看与奖励消融.csv` 中（由 `python recheck_results.py` 复核）。学术研究如需特定消融分支的原始权重文件，可通过 GitHub Issues 或 Hugging Face Discussions 申请获取。

---

## 3. 原始集群守护脚本与本地复现环境边界

- **本地推理与复核请勿运行集群守护脚本**：公开用户验证分数与推理仅需根目录的 `recheck_results.py`、`download_weights.py`、`run.py` 与 `smoke.py`。
- **集群归档脚本说明**：`radiomind/src/node_worker_daemon.py`、`alignment/src/v3_worker_daemon.py` 以及 `../model/src/env.sh`、`launch.sh` 为原始多节点 V100 集群分布式训练时的调度与挂载脚本（包含原始集群工作目录变量与节点临时缓存清理逻辑），仅作为原始训练参数与分布式拓扑的可追溯记录保留。
- **在独立环境重新训练**：
  1. 请为输出与运行缓存指定**全新的独立可写目录**（配置 `RT41`、`RT4`、`RUNTIME`、`RT_RUN_DIR` 环境变量），切勿将训练缓存或临时轨迹写回已密封的评测目录。
  2. T3 监督训练通过 `pack41.py`、`nested.py` 构造训练/开发缓存后由 `fit3.py` 读取；T4 由 `prep4.py` 构造 `artifacts/t4/{train,dev}_{x,y}.npz` 后由 `fit4.py` 读取（仅训练/开发缓存路径在校验清单摘要后显式开启 `allow_preencoded=True`，评测与推理路径一律强制读取原始 `[N, 2, 1024]` I/Q 波形）。
  3. 策略训练通过 `rollout.py` 在训练/开发划分上生成冻结主干状态轨迹，再运行 `grpo41.py` 优化末层策略分支。
