# Jay-LLM M2 数据与 7M Pilot 设计

## 1. 决策与目标

本设计在 M0/M1/M1.5 已完成的基础上进入 M2。用户已批准继续采用“从随机权重训练”的方案 A，并选择“中文维基百科 + 公版中文文学”的混合语料路线。

M2 的目标是建立可审计的正式数据入口、训练 24K 中文 ByteLevel BPE tokenizer，并使用约 7M 参数模型完成一次有独立验证集的受限预训练。M2 不宣称完成 Jay-LLM-50M，也不包含指令微调或聊天能力。

冻结边界：

- 用户手动下载语料，项目代码不主动联网抓取数据。
- 数据下载总量不超过 300 MB；任何单个文件也不得超过 300 MB。
- 单次训练硬上限为 20 分钟，始终低于用户规定的 30 分钟。
- 旧 M1 checkpoint 和界面保持可用，不覆盖、不迁移。
- 正式 tokenizer 从训练集重新训练，因此 M1 的 512 词表 checkpoint 不能恢复到 M2。
- 参考仓库继续只读，不修改、不重置。

## 2. 人工下载清单

所有文件放在项目根目录的 `data/raw/m2/` 下。大文件和原始语料继续由 `.gitignore` 排除。

### 2.1 中文维基百科

目标文件：

```text
data/raw/m2/wikipedia/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2
```

下载地址：

```text
https://dumps.wikimedia.org/zhwiki/20260701/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2
```

已核对的官方属性：

- 快照日期：2026-07-01。
- HTTP Content-Length：254,477,992 bytes。
- Last-Modified：2026-07-06 12:02:03 GMT。
- SHA-1：`d875bd3c8a4a2ef7ad5a52ba2006279286ca42bd`。
- MD5：`8f084ff6e23f78e5b6b9044e2c7d5356`。
- 许可：CC BY-SA 4.0 与 GFDL；每篇处理后文档记录标题、revision ID、稳定页面 URL 和许可。

完整 3.3 GB 中文维基 dump 明确不下载。

### 2.2 Project Gutenberg 公版中文文本

六个 UTF-8 文件放在 `data/raw/m2/gutenberg/`：

| 作品 | Gutenberg ID | 目标文件 | 下载地址 | 核对大小 |
|---|---:|---|---|---:|
| 西游记 | 23962 | `pg23962.txt` | `https://www.gutenberg.org/ebooks/23962.txt.utf-8` | 2,264,069 bytes |
| 红楼梦 | 24264 | `pg24264.txt` | `https://www.gutenberg.org/ebooks/24264.txt.utf-8` | 2,663,455 bytes |
| 三国志演义 | 23950 | `pg23950.txt` | `https://www.gutenberg.org/ebooks/23950.txt.utf-8` | 1,863,656 bytes |
| 儒林外史 | 24032 | `pg24032.txt` | `https://www.gutenberg.org/ebooks/24032.txt.utf-8` | 853,632 bytes |
| 警世通言 | 24141 | `pg24141.txt` | `https://www.gutenberg.org/ebooks/24141.txt.utf-8` | 1,176,833 bytes |
| 中国小说史略 | 25559 | `pg25559.txt` | `https://www.gutenberg.org/ebooks/25559.txt.utf-8` | 686,972 bytes |

这些目录项均标记 `copyright=false`，所选作者或原作年代也满足公版筛选。处理时移除 Project Gutenberg 头尾许可与商标文本，只把作品正文送入训练；原始文件仅本地保存。文件可能由 Gutenberg 重新打包，因此处理前记录实际 SHA-256、字节数、最终重定向 URL 和获取日期，不用当前 Content-Length 冒充永久哈希。

七个文件当前合计 263,986,609 bytes，约 251.8 MiB，低于冻结的 300 MB 下载预算。

## 3. 数据架构与处理流程

实现增加一个只读来源规格和四个边界清楚的处理阶段：

1. `verify_sources`：检查七个文件是否存在、是否为普通文件、总字节数是否小于等于 300 MB；维基文件必须通过固定 SHA-1 和 MD5；Gutenberg 文件必须为 UTF-8、包含对应电子书 ID 和许可边界，并计算 SHA-256。
2. `extract_corpus`：流式解压维基 BZip2/XML，只接收 namespace 0、非重定向正文；移除模板、表格、引用、分类和控制标记，保留可读链接文字。Gutenberg 按章节切分并移除头尾许可块。不得把完整维基 XML 解压到磁盘。
3. `normalize_and_split`：正文执行 NFKC、OpenCC `t2s`、去空白噪声、最短 200 字符过滤和精确去重。维基清洗后最多保留约 1,200 万字符，六部文学作品约占最终字符量的 20%。使用稳定文档 ID 哈希进行 90%/5%/5% train/validation/test 拆分。
4. `tokenize_and_shard`：只用 train 文档训练 24,000 词表 ByteLevel BPE；三个集合分别流式写为小端 `uint16` 分片，不把全部正文、Token 或窗口同时驻留内存。

中间规范格式为 JSONL，每条至少包含：`document_id`、`source_id`、`title`、`revision_or_ebook_id`、`source_url`、`license`、`split`、`text_sha256`、`character_count` 和 `text`。来源清单另外记录下载与清洗统计，不把训练正文提交 Git。

正式统计必须报告：原始/接受/过滤/去重文档数、各来源字符占比、三个集合字符和 Token 数、词表大小、特殊 Token ID、unk 数、压缩率、所有数据与 tokenizer 哈希。

## 4. M2 模型与训练冻结

M2 pilot 使用以下模型：

```yaml
vocab_size: 24000
context_length: 128
embedding_dim: 128
num_layers: 4
num_heads: 4
ffn_hidden_dim: 512
dropout: 0.1
qkv_bias: false
tie_input_output_embeddings: false
```

现有实现实测精确参数量为 `6,952,192`；float32 权重约 26.5 MiB，包含 AdamW 状态的完整 checkpoint 估算约 79.6 MiB。该模型从 seed 123 的随机权重开始，不能加载 M1 模型权重。

首轮预算为 256 optimizer steps。建议 micro batch 8、gradient accumulation 4、context 128，即最多暴露 `1,048,576` 个训练 Token。正式运行前先做不超过 10 步的 MPS 资源探针；实际 batch 如因统一内存不足可下调，但有效 tokens/update 必须通过增加累积步数保持不变。

训练配置使用 AdamW、warmup、cosine decay、梯度裁剪和 float32。运行时硬上限 20 分钟；到达时间上限时必须优雅保存 checkpoint 和指标，不以异常退出丢失进度。每 64 步对固定数量的 validation 窗口取平均 loss/perplexity，并保存 checkpoint。训练日志继续记录 loss、validation loss、perplexity、tokens/sec、累计 Token、学习率、梯度范数和耗时。

训练结束后使用固定中文提示集分别在 step 0 与最终 checkpoint 上生成，比较可解码性、重复率和明显退化。新 checkpoint 通过环境变量加载到现有 Chainlit 续写界面，不改变默认 smoke checkpoint，直到 M2 验收通过。

## 5. 错误边界

- 缺失、多余、文件名不符、维基校验和不符或累计字节数超过 300 MB 时，数据准备立即停止。
- Gutenberg 若不是 UTF-8、电子书 ID 不符、未找到完整许可边界或目录显示版权受限，则拒绝导入该作品。
- XML/wikitext 清理失败的单篇文档记入 reject 统计；结构级解析错误终止整个流程。
- 任何 split 为空、tokenizer 使用 validation/test、特殊 Token ID 漂移、出现 unk、manifest 与分片不一致时拒绝训练。
- validation 只能读取 validation shard；test shard 在最终一次评估前保持未使用。
- MPS 出现 OOM、NaN/Inf 或无法在 20 分钟预算内完成时，保留诊断和最近 checkpoint，不静默切到 CPU，也不自行延长训练。

## 6. 测试与验收

自动测试覆盖：来源预算与哈希验证、XML/Gutenberg 小夹具解析、标记清理、繁转简、过滤、精确去重、稳定拆分、train-only tokenizer、三分片流式写入、validation 平均 loss、时间上限优雅保存及 checkpoint 恢复。

不在测试中访问网络；所有网络来源只通过人工下载的真实文件做最终集成验证。

M2 完成声明必须附带：

1. 全量 pytest、Ruff 和 compileall 的新鲜结果。
2. 七个原始文件的实际大小和 SHA-256；维基额外匹配固定 SHA-1/MD5。
3. 来源、许可、清洗、拆分和 Token 统计清单。
4. 24K tokenizer 的中英文 round-trip、特殊 ID、unk 和压缩率证据。
5. MPS 资源探针及真实训练耗时小于 20 分钟的证据。
6. train/validation loss、恢复连续性和固定提示生成样例。
7. 新 checkpoint 在本地续写界面实际加载并生成的浏览器验证。
8. 参考仓库保持固定 commit 且工作树干净的复核。

只有 M2 验收通过后，才设计 17M 参数扫描或 M3 的 50M 试训练。
