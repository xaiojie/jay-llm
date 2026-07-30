# Jay-LLM M0/M1 最小训练闭环设计冻结

## 1. 目标与范围

本轮在 `/Volumes/Game/work/LLM大模型` 建立独立的 `Jay-LLM` 项目，从随机权重实现并验证一个 decoder-only GPT 最小训练闭环。

本轮只覆盖：

- M0：Python 3.12/uv 隔离环境、PyTorch MPS 实测、项目结构、README、数据许可规则。
- M1：临时中文/中英混合 BPE、预分词 `uint16` 小分片、tiny GPT 前向与反向、单批次过拟合、生成、完整 checkpoint 保存和恢复。
- 固化正式 `Jay-LLM-50M` 配置，并用代码验证参数量处于 45M-55M。

本轮明确不覆盖：

- 外部或正式中文语料下载。
- 正式 24K tokenizer 的训练结果。
- 1M tokens pilot、50M 模型训练、指令微调、KV Cache、量化或导出。
- 云端模型生成训练数据。

## 2. M0 只读检查基线

检查日期为 2026-07-30，结果如下：

- 项目根目录开始时为空，未处于任何 Git 仓库；M0 将在该目录初始化独立 `main` 仓库。
- 主机为 Apple M4、16 GB 统一内存、arm64、macOS 26.5.2。
- 项目所在卷检查时约有 251 GiB 可用空间。
- 系统 `/usr/bin/python3` 为 3.9.6，不修改、不安装项目依赖。
- 已发现独立 Python 3.12.11：`/Users/jay/.local/share/uv/python/cpython-3.12.11-macos-aarch64-none/bin/python3.12`。
- 当前 PATH 中没有可执行的 `uv`；M0 需以小于 1 GB 的依赖下载预算重新安装 `uv`，再创建项目 `.venv`。
- 当前系统 Python 与上述 Python 3.12 均没有 PyTorch，因此安装隔离依赖前不能确认 MPS。
- 参考仓库存在且工作树干净，HEAD 为要求的 `f77106d3c66dc249e6b16e4b056534b4ca1820e6`，大小约 10 MB。它只读保留在原路径，不复制、不修改、不重置。
- 技术交接文件 SHA-256 为 `2ec94060cc4dc19db4f6c3ddb589c52c69e22eb58d00287f86996025b7e955dc`。

## 3. 方案比较与选择

### 方案 1：ByteLevel BPE + 原生 PyTorch（采用）

使用 Hugging Face `tokenizers` 训练 ByteLevel BPE，模型和训练循环仅使用原生 PyTorch。ByteLevel 初始字节表保证未见中文字符仍可编码，特殊 Token、持久化和无损解码边界清楚。预分词数据写为小端 `uint16` 分片，并通过 memory map 按窗口读取。

### 方案 2：SentencePiece BPE

SentencePiece 的单模型文件便于部署，中文效果成熟；但 tiny 语料下需要额外处理 `hard_vocab_limit`、byte fallback 和四个特殊 ID，M1 的配置分叉更多。本轮不采用。

### 方案 3：手写朴素 BPE

最接近教材教学过程，但参考实现本身明确是朴素教学版本。Unicode、特殊 Token、未知字符、性能和模型文件兼容性不足以作为后续 24K tokenizer 的工程基线。本轮不采用。

## 4. 冻结架构

### 4.1 依赖与环境

- Python 固定为 3.12。
- `torch>=2.9,<3`，以参考仓库对稳定 MPS 的版本建议为下限。
- `tokenizers>=0.21,<1`、`PyYAML>=6,<7`、`numpy>=2,<3`。
- 测试使用 `pytest>=8,<10`。
- 通过 `uv.lock` 固化解析结果；系统 Python 3.9 不参与运行。
- 依赖安装完成后记录 `.venv` 和 uv 缓存增量，必须明显低于 1 GB；不下载任何语料数据。

### 4.2 模型

`GPTModel` 由以下原生 PyTorch 单元组成：

- Token embedding 与 learned absolute position embedding。
- 显式 Q/K/V 投影、scaled dot-product、上三角 causal mask 和输出投影。
- pre-norm Transformer block、残差、GELU、两层 FFN、dropout。
- 最终 LayerNorm 和独立、无 bias 的输出头；输入输出 embedding 不绑定。

正式配置保持交接参数：词表 24,000、上下文 512、维度 512、8 层、8 头、FFN 2,048、dropout 0.1、QKV 无 bias。按冻结结构精确参数量应为 `50,045,952`。

M1 tiny 配置使用：词表取临时 tokenizer 的实际词表大小（目标 512）、上下文 32、维度 64、2 层、4 头、FFN 256、dropout 0.0。它只用于快速正确性验证。

### 4.3 Tokenizer 与 smoke 数据

- 训练器采用 `tokenizers.models.BPE`、ByteLevel pre-tokenizer/decoder、完整 256 字节初始 alphabet。
- 特殊 Token 的冻结顺序和 ID 为：`<|pad|>`=0、`<|unk|>`=1、`<|bos|>`=2、`<|eos|>`=3。
- tokenizer 自身不做有损 Unicode normalizer；数据清洗层统一执行 NFKC。
- M1 smoke fixture 只摘录用户提供交接文件中的非敏感原句，不新增云端生成训练语料。它仅用于本地链路测试，来源哈希和“不得作为正式预训练语料”限制写入元数据。
- 每个文档编码后追加 EOS。特殊 Token ID、实际词表大小、输入字符数、Token 数、unk 数、字符覆盖率、压缩率和 tokenizer SHA-256 写入 metadata。

### 4.4 数据流

1. 读取 M1 fixture，按空行形成文档。
2. 每篇文档去首尾空白、NFKC 规范化、过滤空文档、按规范化文本 SHA-256 精确去重。
3. 文档通过 SHA-256 余数确定 train/validation/test，保证相同文档不会跨集合；M1 训练 fixture 可显式固定为 train，以免极小样本产生空训练集，拆分算法另有行为测试。
4. 逐文档编码并追加 EOS，写入小端 `uint16` `.bin`，同时写 JSON manifest。
5. `TokenWindowDataset` 使用 `numpy.memmap`，按 `context_length + 1` 切片，返回 `input=tokens[:-1]`、`target=tokens[1:]`，不把所有窗口常驻内存。

正式 `.txt`/`.jsonl` 多来源接入、许可证清单和大语料分片编排属于 M2；M1 的接口不得阻止后续增加这些能力。

### 4.5 训练、日志与恢复

- 设备优先级为 CUDA → MPS → CPU；显式请求不可用设备时直接报错，不静默回退。
- 默认 float32；M1 不启用 mixed precision。
- AdamW、梯度累积、线性 warmup、cosine decay、梯度裁剪均由模块化代码实现。
- 每次 optimizer update 记录 step、loss、可选 validation loss/perplexity、tokens/sec、累计 tokens、学习率、elapsed seconds 到 JSONL。
- 训练 loop 接受 `max_steps` 与 `max_runtime_minutes`。M1 配置的 runtime 上限为 5 分钟；任何本轮命令不得配置超过 30 分钟。
- checkpoint 原子写入模型、优化器、scheduler、完成 step、累计 tokens、模型/训练配置、tokenizer SHA-256，以及 Python/Torch/MPS（可用时）随机数状态。
- resume 校验模型配置和 tokenizer SHA-256 后恢复完整状态；校验失败必须中止，不能只载入权重继续。
- 固定提示生成支持 greedy、temperature、top-k 和 EOS 停止。

### 4.6 目录与职责

```text
.
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── configs/
│   ├── smoke.yaml
│   └── jay-llm-50m.yaml
├── docs/
│   ├── data-policy.md
│   ├── m0-environment.md
│   └── superpowers/{specs,plans}/
├── src/jay_llm/
│   ├── __init__.py
│   ├── config.py
│   ├── device.py
│   ├── tokenizer.py
│   ├── data.py
│   ├── model.py
│   ├── generation.py
│   ├── schedule.py
│   ├── checkpoint.py
│   └── train.py
├── scripts/
│   ├── train_tokenizer.py
│   ├── pretokenize.py
│   ├── train.py
│   └── generate.py
├── tests/
│   ├── fixtures/m1_smoke.txt
│   ├── test_tokenizer.py
│   ├── test_data.py
│   ├── test_attention.py
│   ├── test_model.py
│   ├── test_schedule.py
│   ├── test_overfit.py
│   └── test_checkpoint_resume.py
├── data/{raw,processed}/
└── outputs/
```

生产模块保持单一职责：配置解析、设备选择、tokenizer、分片数据、模型、生成、scheduler、checkpoint 和训练互不混写。CLI 脚本只负责参数解析和调用生产接口。

## 5. 错误边界

- 模型配置拒绝非正维度、`embedding_dim % num_heads != 0`、上下文越界和词表不适合 `uint16`。
- tokenizer 训练后若四个特殊 ID 不符合冻结值、实际词表无法编码 fixture 或出现 unk，立即失败。
- 分片 manifest 与实际字节数、dtype、tokenizer hash 不一致时拒绝加载。
- 数据不足 `context_length + 1` 时给出可操作错误，不产生空 DataLoader 后再失败。
- loss/梯度出现 NaN 或 Inf 时停止训练并保存诊断信息，不继续写“成功” checkpoint。
- checkpoint 缺少必需键、配置不符或 tokenizer 不符时拒绝恢复。
- 显式 `mps` smoke test 不能被 CPU fallback 冒充。

## 6. 验证与验收证据

自动测试必须覆盖：

- tokenizer 中英文与特殊 Token round-trip、固定特殊 ID、文档间 EOS。
- NFKC、空文档过滤、精确去重、哈希拆分稳定性、next-token 标签右移和 memory-map 窗口。
- causal 性：改变未来 Token 不得改变更早位置 logits。
- tiny 前向 shape、反向梯度有限值、正式配置参数量 `50,045,952` 且位于 45M-55M。
- warmup/cosine 边界值。
- 单批次过拟合时 loss 明显下降。
- checkpoint 后新模型输出一致、step/tokens/scheduler/RNG 恢复；恢复分支下一次更新与不中断分支一致。

M0/M1 最终需提供以下新鲜证据：

1. `uv run pytest` 全量通过。
2. 显式 MPS 的 tensor 运算和 tiny 模型前向/反向通过。
3. 实际 M1 训练日志显示 loss 下降，且训练耗时小于 30 分钟。
4. checkpoint 保存后由新的命令恢复，step 和累计 tokens 连续。
5. 恢复后的模型生成出一段可解码文本。
6. 项目大小、下载缓存增量和所有生成数据总量低于 1 GB。
7. 参考仓库 HEAD、状态和文件哈希在结束时复核，证明未修改。

## 7. 设计冻结结论

本设计沿用用户已经确认的方案 A，并将 M1 限定在可在数分钟内完成的极小闭环。任何需要正式语料、24K tokenizer、1M 以上 Token 或 50M 模型训练的动作都必须进入 M2/M3，并在执行前重新向用户报告数据量、磁盘、内存、Token 数和预计耗时。
