# Jay-LLM M1.5 本地续写界面设计冻结

## 1. 目标与定位

在现有 M0/M1 最小训练闭环之上增加一个仅监听本机的 Chainlit 可视化界面，让用户可以在浏览器中输入提示词，并看到当前 Jay-LLM checkpoint 的逐步续写结果。

本阶段的产品名称固定为 **“Jay-LLM M1.5 本地续写演示”**。界面必须明确说明：

- 当前 checkpoint 是 167,296 参数、32-token 上下文的 M1 smoke 模型。
- 每条输入独立处理，不把界面中可见的历史消息送回模型。
- 输出只是 next-token continuation，不代表问答、指令遵循或聊天能力。
- 真正的多轮聊天属于后续正式预训练和指令微调阶段。

本阶段不得把 UI 的可用性描述为模型已经具备聊天能力。

## 2. 范围

本阶段覆盖：

- 将 Chainlit 作为独立的可选 UI 依赖。
- 复用 `reasoning-from-scratch/chG` 的 Chainlit 事件与流式消息思路。
- 使用 Jay-LLM 自己的 config、ByteLevel BPE tokenizer、GPT 模型和 checkpoint。
- 增加不恢复优化器、scheduler 或 RNG 的推理加载路径。
- 增加逐 token 生成接口，并保持现有 `scripts/generate.py` 行为兼容。
- 在浏览器中显示运行模式、设备、checkpoint step、上下文长度和能力边界。
- 使用真实 M1 checkpoint 在 MPS 上完成浏览器端输入与输出验证。

本阶段不覆盖：

- Qwen3 或其他外部模型的加载、权重下载或兼容层。
- 正式语料、预训练、继续训练或指令微调。
- Qwen ChatML、system/user/assistant 模板或模型侧会话历史。
- KV Cache、量化、模型导出、联网搜索、文件上传或公开部署。
- 用户账户、持久化会话、远程访问或局域网暴露。

## 3. 上游复用与许可边界

参考实现固定为 `rasbt/reasoning-from-scratch` commit `d7c1f90b28b206e2f67ab9da0259c7b958bd7715` 下的 `chG/01_main-chapter-code/qwen3_chat_interface_multiturn.py`。

采用以下复用方式：

- 复用 Chainlit 的 `on_chat_start`、`on_message`、空消息创建和 `stream_token` 交互骨架。
- 不复制 Qwen3 模型加载、Qwen tokenizer、ChatML 构造、KV Cache 或 38,912-token 默认生成参数。
- Jay-LLM 中的衍生脚本保留 Sebastian Raschka 的 Apache-2.0 来源说明，增加显著的 Jay-LLM 修改声明。
- 项目保留 Apache-2.0 许可所要求的版权和来源信息；不修改上游参考仓库。

不把整个 `reasoning_from_scratch` 包作为运行依赖。这样可以避免无关的 Jupyter、SymPy、Matplotlib 和 Qwen 代码，也不会触发大小为 1,503,378,869 字节的默认 Qwen3 权重下载。

## 4. 冻结架构

### 4.1 依赖

`pyproject.toml` 新增独立 `ui` dependency group：

```toml
[dependency-groups]
ui = [
  "chainlit>=2.8.3,<3",
]
```

核心训练与生成依赖保持不变。`uv.lock` 固化解析结果。只允许下载 Python UI 依赖，不下载模型或数据，总新增下载和落盘量必须明显低于 1 GB。

### 4.2 推理 checkpoint 加载

`src/jay_llm/checkpoint.py` 增加专用推理加载函数。它必须：

1. 使用当前 schema、模型配置、训练配置和 tokenizer SHA-256 校验完整 checkpoint。
2. 只把 `model_state` 恢复到模型并返回 `TrainState`。
3. 不构造或恢复 optimizer、scheduler、Python/Torch/MPS RNG。
4. 对缺失文件、schema 不符、配置不符、tokenizer 不符和参数键不符保持严格失败。

当前 checkpoint 文件仍物理包含训练状态；本阶段不重新导出轻量权重文件，也不接受界面上传的任意 checkpoint。`torch.load` 仅用于项目自己生成的受信任本地文件。

### 4.3 推理运行时

新增 `src/jay_llm/inference.py`，定义单一职责的运行时对象和加载入口：

- 读取 YAML config 并按现有设备规则选择 CUDA、MPS 或 CPU。
- 计算并校验 tokenizer SHA-256。
- 校验 tokenizer 实际词表与模型配置一致。
- 构建 `GPTModel`，调用专用推理 checkpoint 加载函数。
- 暴露 tokenizer、model、device、context length 和 checkpoint step 给 CLI/UI。
- 把空白输入转换为 BOS；非空输入不自动添加 Qwen 或聊天特殊标记。
- 输入超过上下文时只保留最后 `context_length` 个 token，并返回“发生截断”的结构化标志供 UI 提示。

运行时加载失败必须阻止 UI 启动，不能回退到随机权重或另一设备。

### 4.4 流式生成

`src/jay_llm/generation.py` 增加同步 token iterator。greedy、temperature、top-k、EOS 和滑动上下文语义必须与现有 `generate()` 一致；`generate()` 改为复用该 iterator，并继续返回“原始输入 + 新 token”的完整 tensor。

流式接口必须：

- 验证输入 shape、上下文、temperature、top-k 和 token 数参数。
- 在生成期间切换到 eval 和 inference mode，结束或异常后恢复模型原 training 状态。
- 每次只产出一个 `[batch, 1]` token tensor。
- 生成 EOS 后停止；EOS 可以在核心 token 流中出现，但 UI 不显示特殊 token。
- 不在本阶段实现 KV Cache。

ByteLevel BPE 的一个 Unicode 字符可能跨多个 token。UI 端必须缓冲 token ID，直到累计解码不再包含 Unicode replacement character，再发送稳定文本片段，避免逐 token 解码产生错误的 `�` 字符。

### 4.5 Chainlit 应用

新增 `scripts/chat_app.py`。Chainlit 控制命令行参数，因此应用使用以下环境变量：

- `JAY_LLM_CONFIG`，默认 `configs/smoke.yaml`。
- `JAY_LLM_CHECKPOINT`，默认 `outputs/m1-smoke/run/checkpoints/step-000040.pt`。
- `JAY_LLM_DEVICE`，默认 `auto`。
- `JAY_LLM_MAX_NEW_TOKENS`，默认 `16`，必须为正数。
- `JAY_LLM_TEMPERATURE`，默认 `0.0`，必须为非负数。
- `JAY_LLM_TOP_K`，默认不启用；设置时必须为正数。

启动时只加载一次模型。所有会话共享只读模型，并通过一个进程内异步锁串行执行推理，避免多个 Chainlit 会话同时操作同一个 MPS 模型。

每次会话开始时发送说明消息，包含：

- “本地续写演示”标题。
- 当前设备、checkpoint step 和 context length。
- “无会话历史、不是聊天模型”的明确说明。

每次用户消息独立编码并生成：

1. 输入被截断时，先发送独立的系统提示。
2. 创建空的 assistant 消息并逐块发送 Unicode 安全文本。
3. EOS 不显示。
4. 如果模型只生成 EOS 或没有可见字符，显示“模型未产生可见续写（可能立即生成了 EOS）”，避免出现无法解释的空气泡。
5. 不把 assistant 输出或先前用户消息加入下一轮模型输入。

Chainlit 服务只绑定 `127.0.0.1`。README 提供启动命令和 `http://127.0.0.1:8000` 地址，不提供公网或局域网暴露说明。

### 4.6 页面说明

新增根目录 `chainlit.md`，使用中文解释：

- 这是 M1.5 续写验证界面。
- 推荐输入接近 smoke 语料的短提示，例如 `Jay-LLM 是`。
- 问答、事实可靠性和多轮记忆尚不可用。
- 后续能力需要正式预训练和指令微调。

不复用上游 Qwen/书籍 logo，不增加自定义前端构建链。

## 5. 文件职责

```text
.
├── chainlit.md                         # 浏览器欢迎说明
├── pyproject.toml                      # 新增可选 ui dependency group
├── uv.lock                             # 固化 Chainlit 依赖
├── README.md                           # 安装、启动、限制和停止方法
├── scripts/
│   └── chat_app.py                     # Chainlit 事件与 Jay runtime 适配
├── src/jay_llm/
│   ├── checkpoint.py                   # 增加严格的推理 checkpoint 加载
│   ├── generation.py                   # 增加 token iterator
│   └── inference.py                    # config/tokenizer/model 推理运行时
└── tests/
    ├── test_checkpoint_inference.py    # 推理加载及不恢复训练状态
    ├── test_generation.py              # 流式与非流式等价、错误和状态恢复
    └── test_inference.py               # 输入准备、截断和运行时元数据
```

静态说明和依赖配置不单独增加行为测试；所有新增 Python 函数必须先有失败测试，再写最小实现。

## 6. 错误边界

- 环境变量路径不存在时，启动失败并显示具体绝对路径。
- 数值环境变量格式错误或越界时，启动失败并指出变量名。
- config、tokenizer 或 checkpoint 不匹配时，沿用严格校验错误，不加载部分权重。
- 显式请求不可用设备时直接失败，不静默回退。
- 输入过长时仅在 token 层左截断，并向用户提示实际保留长度。
- 单次生成异常时结束该消息并显示本地错误提示，不把 Python traceback 作为模型输出。
- 同一进程的生成任务串行；本阶段不承诺多用户吞吐。

## 7. 验证与验收

自动验证必须提供新鲜证据：

1. 新测试先因目标行为缺失而失败，再在实现后通过。
2. `uv run pytest` 全量测试通过。
3. `uv run ruff check .` 通过。
4. `uv run python -m compileall src scripts tests` 通过。
5. 现有 `scripts/generate.py` 仍能从 step-40 checkpoint 生成，证明 CLI 兼容。
6. Chainlit CLI 能在 `127.0.0.1:8000` 启动，并加载 step-40 checkpoint 到 MPS。
7. 真实浏览器中可见欢迎说明和能力边界；提交 `Jay-LLM 是` 后出现续写或明确的 EOS 空输出提示。
8. 浏览器截图用于人工视觉检查布局、中文渲染、输入框、消息气泡和状态说明。
9. UI 验证后复核 Git 状态，确保没有意外修改参考仓库或生成未说明的大文件。
10. 依赖和全部新增产物的增量明显低于 1 GB，且没有模型或数据下载。

## 8. 设计冻结结论

M1.5 采用“复用 Chainlit 交互骨架 + Jay-LLM 薄适配层”的方案。它交付的是可视化、可验证的本地续写入口，不改变 M1 checkpoint 的能力结论，也不提前引入 M2/M3 的数据和训练工作。
