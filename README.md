# PaSa RL Literature Agent

## 1. 项目简介

将学术问题转成多步文献检索任务。Agent 在步骤、搜索与阅读预算内执行结构化动作，按观测更新候选，再提交选中的文献。工程包含可计算奖励的离线环境、Qwen3-1.7B LoRA SFT 与 PPO 训练入口，以及连接外部学术数据源的在线检索服务。

## 2. 系统架构

```mermaid
flowchart TD
    UI["React / API 调用方"] --> API["FastAPI 与模型注册表"]
    API --> Local["本地推理 Runner"]
    API --> Online["在线推理 Runner"]
    Local --> Actions["动作解析与校验"]
    Actions --> Env["离线 LiteratureEnvironment"]
    Env --> Retrieval["BM25 / Dense / RRF / 可选重排"]
    Env --> Citation["引用图与论文元数据"]
    Env --> Obs["观测、轨迹与奖励"]
    Obs --> Local
    Online --> Plan["多查询规划与在线动作"]
    Plan --> Search["OpenAlex / Serper"]
    Search --> OnlineRank["候选合并、Cross-Encoder 与结果整理"]
    OnlineRank --> Online
```

```mermaid
flowchart TD
    Expert["专家轨迹与 SFT 样本"] --> SFT["Qwen3 LoRA SFT"]
    SFT --> Policy["SFT 初始化的策略与价值头"]
    Policy --> Rollout["离线环境 rollout"]
    Rollout --> Buffer["动作 log-prob、价值、奖励与终止"]
    Buffer --> GAE["GAE 与 return"]
    GAE --> PPO["PPO minibatch 更新"]
    PPO --> Policy
```

## 3. 核心功能

| 路径 | 实现 |
| --- | --- |
| 离线环境 | 查询改写、BM25、Dense、Hybrid、可选重排、引用扩展、阅读和结束。环境能力决定可执行动作。 |
| 本地推理 | 规则基线、Fake Policy 与可加载的 Qwen base/SFT/PPO 策略共享动作协议和轨迹结构。 |
| 在线推理 | 查询规划产生多条检索查询，在线环境支持关键词搜索、引用扩展和 Stop。AcademicSearch 走 OpenAlex 优先、Serper 补充，最终对候选去重、重排并整理。 |
| 模型训练 | SFT 脚本训练 Qwen3 LoRA adapter，PPO 脚本加载 base 与 SFT adapter，在离线任务上采集轨迹并更新策略和值函数。 |
| Web 演示 | React 接入 FastAPI，展示模型可用性、检索候选与轨迹。Mock 模式使用软件构造的小语料和 Fake Policy。 |

## 4. 核心技术实现

**状态与动作。** `AgentState` 跟踪原始与当前查询、动作历史、召回和候选 ID、已读及已选论文、预算和终止原因。JSON 动作由 parser 和 validator 审查。八个动作名称为 `RewriteQuery`、`KeywordSearch`、`SemanticSearch`、`HybridSearch`、`Rerank`、`ExpandCitation`、`ReadPaper`、`Stop`。默认 SciFact 能力配置对重排和引用扩展有限制。阅读提供语料中的标题、摘要等元数据。

**检索。** BM25 对标题、摘要与关键词使用可配置权重。Dense 使用编码器与 NumPy 向量索引。Hybrid 对 BM25、Dense 候选按倒数排名融合；Cross-Encoder 在配置开启时对候选打分重排。Citation Graph 按入边或出边扩展论文关系。在线后端不调用本地 BM25/Dense/RRF 链路。

**奖励与策略更新。** 离线奖励结合 Recall/MRR 增量、新相关文献、首次命中和正确停止奖励，并扣除动作、重复、非法操作和超预算成本。相关性标签留在评估与奖励侧。SFT 数据构建器从专家轨迹生成监督样本，collator 用 assistant mask 计算目标 token 损失。PPO 回收动作 token 的 log-prob、价值估计及奖励，用 GAE 向后计算 advantage 与 return，再基于新旧策略比率构建裁剪损失、价值损失、熵与可选 reference KL。更新主循环位于 `src/training/ppo_trainer.py`，训练脚本使用本项目的 PPO 实现。

## 5. 项目目录结构

| 路径 | 内容 |
| --- | --- |
| `src/agent/`、`src/environment/` | 动作协议、状态、预算、奖励与环境 |
| `src/retrieval/`、`src/inference/` | 本地与在线检索、策略加载、动作循环、结果整理 |
| `src/training/`、`src/models/` | SFT 样本与 mask、PPO 核心、Qwen 加载 |
| `src/benchmarks/`、`src/evaluation/` | BEIR 适配、拆分、检索和 Agent 指标 |
| `src/api/`、`frontend/` | FastAPI、React/TypeScript/Vite 前端和依赖锁 |
| `configs/`、`scripts/`、`tests/`、`docs/` | 配置、训练与测试入口、少量合成 fixture、数据格式 |

## 6. 技术栈

Python 3.10、FastAPI、Pydantic、PyTorch、Transformers、PEFT、rank-bm25、NumPy、Sentence Transformers、React、TypeScript、Vite。在线检索接入 OpenAlex 和 Serper。

## 7. 环境搭建

```shell
conda create -n pasa-agent python=3.10 -y
conda activate pasa-agent
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

GPU、真实模型、在线检索和训练数据配置见 [ENVIRONMENT.md](ENVIRONMENT.md)。

## 8. 项目运行

从项目根目录启动默认 Mock API。打开 `http://127.0.0.1:8000/docs`，调用 `POST /api/agent/run`，例如 `{"query":"keyword and semantic retrieval","model":"base","max_steps":6}`。Mock 中的模型名称仅用于演示统一接口。

```shell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

如需 UI，在第二个终端运行以下命令，打开 `http://127.0.0.1:5173`。

```shell
cd frontend
npm ci
npm run dev
```

## 9. 测试与验证

`scripts/smoke_environment.py` 用合成语料验证动作、预算、状态与奖励。PPO smoke 和单元测试使用测试策略和小张量检查 rollout、GAE、loss 及更新。具体实测范围见环境说明。

## 10. 项目局限与注意事项

真实 Qwen 推理需要本地模型，在线检索需要配置 Serper Key 和本地重排模型，OpenAlex Key 可按需配置。LoRA 训练和 SciFact 评估需要另行准备有权使用的语料、标注和数据切分。代码实现允许验证训练流程，作品集不附带完整训练结果和权重。

## 11. 后续优化方向

在同一冻结数据切分下对比规则基线、SFT 和 PPO 的检索收益与动作成本，并记录在线回退比例、调用成本和重排增益。

