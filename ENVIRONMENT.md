# PaSa Agent 环境说明

## 基础环境

验证使用 Windows、Conda Python 3.10.20 和 PyTorch 2.5.1+cpu。Linux 可使用相同入口，GPU 训练和跨平台兼容性需在目标机器验证。

```shell
conda create -n pasa-agent python=3.10 -y
conda activate pasa-agent
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

测试安装 `python -m pip install pytest==9.1.1`。仅运行 Mock 和合成检索测试时可使用 CPU。真实模型部署按需安装 `python -m pip install transformers==5.16.1 peft==0.20.0 accelerate==1.2.1 sentence-transformers==6.0.0`，这些是本机记录的版本。全新环境解析和真实权重加载应在部署机重新检查。检索索引使用 NumPy，PPO 训练循环由项目实现。

正式 LoRA SFT 入口检查 CUDA。使用 NVIDIA GPU 时，选用与驱动匹配的 PyTorch CUDA 构建，并以 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` 检查。CPU 验证对应 `torch.version.cuda=None`。显存占用受上下文长度、batch size、轨迹数量和计算精度影响。

## 模型和数据位置

| 资源 | 路径及用途 |
| --- | --- |
| Qwen/Qwen3-1.7B | 自行从模型发布方获取完整本地快照，放入 `models/Qwen3-1.7B`。配置保留本地加载。 |
| BAAI/bge-small-en-v1.5 | 自行获取后放入 `models/bge-small-en-v1.5`，用于离线 Dense 检索。 |
| cross-encoder/ms-marco-MiniLM-L6-v2 | 自行获取后放入 `models/ms-marco-MiniLM-L6-v2`，在线构建器加载它。 |
| SFT、PPO adapters | 由训练生成或按授权提供。推理默认路径在 `configs/inference.yaml` 中，只有目录存在时在线 API 注册对应 adapter。 |
| 语料与任务 | 自行准备论文元数据、检索任务与相关性标注，格式见 [文档](docs/data_format.md)。本地 SciFact API 从 `data/benchmarks/scifact/processed/papers.jsonl` 读取语料。训练与评估按各入口的参数及 YAML 设置数据路径。 |

`configs/retrieval.yaml` 的模型路径相对项目根目录，也可以改为自己的本地路径。语料应与索引绑定，更新语料后需重建或使用匹配索引。

## Mock API 与前端

```shell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

前端锁文件要求 Node `^20.19.0 || >=22.12.0`，此前打包使用 Node 24.18.0 和 npm 11.16.0。另开终端运行：

```shell
cd frontend
npm ci
npm run dev
```

开发页为 `http://127.0.0.1:5173`。前端默认访问 `http://127.0.0.1:8000`。如调整后端地址，设置 `VITE_API_BASE`，同时保证浏览器访问来源符合后端 CORS 设置。构建验证入口是 `npm run build`。

## 在线推理和本地模型推理

可直接在 shell 设置环境变量并使用普通启动命令。若希望从文件加载，先运行 `python -m pip install "python-dotenv>=1,<2"`，复制 `.env.example` 为 `.env`，再用 `python -m uvicorn src.api.app:app --env-file .env --host 127.0.0.1 --port 8000`。

| 配置 | 用途 |
| --- | --- |
| `AGENT_MODEL_MODE=mock`、`RETRIEVAL_MODE=mock` | 默认合成语料及 Fake Policy，便于离线查看 API。 |
| `AGENT_MODEL_MODE=base`、`RETRIEVAL_MODE=online` | 本地 Qwen 加在线检索。需要有效 `SERPER_API_KEY`、现存的 `BASE_MODEL_PATH` 和本地重排模型。`OPENALEX_API_KEY` 可选。 |
| `RETRIEVAL_MODE=scifact` | 本地 SciFact 语料与模型注册表。从 `configs/inference.yaml` 管理启用的模型及 checkpoint 路径，从 `configs/retrieval.yaml` 管理本地检索。 |

## 训练入口

从项目根运行，先通过 `--help` 查看正式参数。以下示例假设已完成数据准备与 GPU 环境配置。

```shell
python scripts/train_sft_qwen_lora.py --model-path models/Qwen3-1.7B --train-file data/sft/scifact/train_v2.jsonl --dev-file data/sft/scifact/dev_v2.jsonl --output-dir checkpoints/qwen3-1.7b/sft_formal
python scripts/train_ppo_qwen_lora.py --config configs/ppo_qwen3_1_7b.yaml --base-model-path models/Qwen3-1.7B --sft-adapter-path checkpoints/qwen3-1.7b/sft_formal/best_adapter --train-tasks data/benchmarks/scifact/processed/rl_train_tasks.jsonl --output-dir checkpoints/qwen3-1.7b/ppo
```

PPO 运行参数、路径和必需文件由配置与 preflight 检查。用于 PPO 更新的数据应为 RL train split。若将训练产物用于推理，在 `configs/inference.yaml` 中检查所选 adapter 目录。

## 测试与常见问题

```shell
python scripts/smoke_environment.py
python scripts/smoke_ppo_pipeline.py
python -m pytest -q
```

Mock 启动时若报缺少模型或 API Key，先检查 shell 中的模式变量。真实模型推理如果报本地模型目录缺失，检查模型目录、tokenizer 文件、运行目录和相关 YAML。若出现 CUDA 不可用，检查驱动及所装 Torch 构建，合成 smoke 可继续使用 CPU。

此前打包验证中，完整 pytest 258 项通过，离线环境 smoke 和 PPO smoke 通过。Mock API 的健康和检索请求通过进程内 ASGI 返回 HTTP 200，前端完成 `npm run build`。本次四项目整理未运行测试。真实模型、完整 SFT/PPO 训练和 OpenAlex/Serper 联调仍需有数据和服务的环境。

