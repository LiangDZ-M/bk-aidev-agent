# aidev_memory

独立的单桶记忆算法 SDK（Python `>=3.11`，MIT）。提供 17 个同步工具，覆盖会话、写入、消解、合并、行为提取、聚类、派生、复核和目录管理。平台应用通过记忆服务接入；模型请求、向量召回和事务提交由宿主控制。

- [快速开始](#快速开始)：用本地 Mock 跑通写入、消解和行为提取。
- [NumPy 矩阵加速](#numpy-矩阵加速)：安装可选依赖、选择计算后端和运行聚类示例。
- [一、记忆算法字段](#一记忆算法字段)：最小记录投影、过程模型和回调协议。
- [二、SDK 函数](#二sdk-函数)：输入、输出、失败与降级约定。
- [三、场景与触发水位](#三场景与触发水位)：12 个场景、调用顺序与平台接入示例。

## 快速开始

在仓库根目录执行 `python -m pip install ./src/plugins/aidev_memory`，或在记忆服务环境安装已发布的固定版本。以下示例可独立运行，无需模型服务、数据库或网络连接。

```python
from aidev_memory import (
    AlgorithmConfig, LLMRequest, MemoryItem, RuntimeHooks,
    extract_behavior_pattern, resolve_memory, write_memory,
)

def call_llm(request: LLMRequest) -> str:
    # 生产环境按 prompt_name 选择模型，依次发送 system_prompt 和 user_prompt，返回原始文本。
    assert request.prompt_name == "extract_behavior_pattern"
    return '{"behavior_pattern":"先局部验证，再扩大范围。"}'

config = AlgorithmConfig(prompt_language="zh", max_retries=2)
attempts = []
hooks = RuntimeHooks(on_llm_attempt=attempts.append)
user_id = "demo"
(cand,) = write_memory(user_id, "发布前先进行小流量验证。", config, type="experience")
decision = resolve_memory(cand, [1.0, 0.0], [], {}, config, llm=call_llm, hooks=hooks)
assert decision.action == "ADD"  # 空召回直接新增，无须模型判定

# 模拟平台提交后回读的活跃版本，额外的平台字段会被忽略。
record = MemoryItem.model_validate({"memory_id": "v1", "status": "active", **cand.model_dump()})
draft = extract_behavior_pattern(record, config, llm=call_llm, hooks=hooks)
assert draft.memory_id == "v1" and draft.behavior_pattern == "先局部验证，再扩大范围。"
assert len(attempts) == 1 and attempts[0].raw_valid
```

### NumPy 矩阵加速

与 `aidev-memory` 一致，SDK 导入时能加载 NumPy 就使用 `float64` 计算，否则自动使用纯 Python。基础安装不主动安装 NumPy；如果宿主已安装 NumPy，基础安装也会启用加速。安装后重启已有的服务进程，无需修改 `AlgorithmConfig` 或调用参数。

以下安装方式任选一种：

```bash
# 在 bk-aidev-agent 仓库根目录，从源码安装加速版
python -m pip install "./src/plugins/aidev_memory[numpy]"

# 在插件目录使用 uv 开发
uv sync --extra numpy

# rc2 发布后，从测试包源安装指定版本
python -m pip install "aidev_memory[numpy]==0.0.1rc2"
```

两种后端的输入均为 `dict[str, list[float]]`，输出均为 SDK 模型或普通 Python 列表。下面的示例可在任一后端运行：

```python
from aidev_memory import AlgorithmConfig, cluster_in_domain_sources

vectors = {"a": [1.0, 0.0], "b": [0.8, 0.6]}
groups = cluster_in_domain_sources(["a"], vectors, AlgorithmConfig())
assert groups[0].sources == ["a", "b"]
```

同域聚类和目录分批使用矩阵乘法计算余弦邻域、质心排序、噪声归组、簇内去重、孤立点配对和拆分原型得分。大矩阵按行分块，DBSCAN 的核心点邻域使用位图保存。跨域聚类与证据复验只对候选对做行为、正文双向量点积。`resolve_memory` 沿用原仓的标量计算。

两种后端使用相同阈值、比较符和排序规则。浮点归约顺序可能影响紧贴阈值的样本；对照 Host/Bench 时应保持两边的 NumPy 安装状态和版本一致。输入维度不一致会报错，不触发后端切换。

## 总体架构与边界

- **核心边界**：平台负责取数、鉴权、调度、并发与单事务提交；SDK 负责单桶无状态算法计算，不持有数据库连接、存储端口、任务队列或跨请求状态，仅通过回调发起单次 LLM 请求。
- **仓库协作**：平台记忆服务安装并调用 `bk-aidev-agent` 发布的 `aidev_memory`；`aidev-memory` 仓库的本地 Host 与 Bench 保持独立运行用于算法迭代评测，与 SDK 保持核心算法、Prompt 与契约同步。
- **包约束**：Python `>=3.11,<4`，基础依赖 `pydantic>=2.11.7,<3`、`PyYAML>=6.0`，可选依赖 `numpy>=1.26`。无框架和数据库驱动依赖，同步 API，独立发版。

```text
src/plugins/aidev_memory/aidev_memory/
├── __init__.py              # 导出 17 个稳定工具、精简模型与回调协议
├── models.py / catalog_models.py / config.py    # 精简输入/输出模型、AlgorithmConfig
├── runtime.py               # LLMRequest / LLMInvoker / RuntimeHooks / 重试与取消
├── prompts/{zh,en}/         # 随包分发的 13 份任务模板 + 1 份记忆类型规范
├── prompt_loader.py         # system/user 双消息渲染、短句柄映射、JSON 兜底校验
├── output_fallbacks.py      # JSON 结构修复、软截断和单次追踪
├── byte_budget.py           # UTF-8 字节预算与安全截断
├── clustering/              # 独立纯计算聚类模块（无 DB、无 LLM、无状态）
│   ├── vectors.py           # NumPy / 纯 Python 双后端：单位化、分块点积、质心、去重、余弦 DBSCAN
│   ├── dream.py             # 同域源聚类、跨域经验碰撞分组
│   └── catalog.py           # 待归类记忆分批、超限主题记忆合并分批、拆分归组
└── tools/
    ├── session.py           # extract_session_memories（内置清洗、脱敏与封批）
    ├── write.py             # write_memory / resolve_memory
    ├── merge.py             # merge_source_memories / merge_derived_memories
    ├── dream.py             # extract_behavior_pattern / derive_memories / review_derived_memory
    ├── catalog.py           # plan_catalog_assignments / propose_topic_split / finalize_catalog_snapshot
    ├── catalog_summary.py   # 节点摘要刷新与预算控制
    └── catalog_render.py    # render_catalog_summary / ToolHandleMap
```

平台的 `MemoryStore`、`VectorAndLexicalIndex`、`CatalogStore`、`LLMClient`、`Embedder` 五个端口保留在宿主适配层。平台先按 `user` / `agent_private` / `shared` 做桶路由、权限与活跃态过滤，再传入本次计算的记录、向量或快照；仅将 `LLMClient` 包装为 `LLMInvoker`。SDK 不连接存储，不启动线程池，也不自动推进游标。审批、人工编辑保护、幂等、配额和失败重调度由平台负责。

---

## 一、记忆算法字段

### 1.1 记忆条目读取字段（`MemoryItem`）

用 `MemoryItem.model_validate(record)` 将平台记录转换为算法输入，忽略顶层额外字段；**平台只需补齐所调工具实际读取的字段**，未读字段可不传：

| 字段 | 类型 | 实际读取该字段的 SDK 工具 | 必填 / 缺省说明 |
| --- | --- | --- | --- |
| `memory_id` | `str` | 使用记录的工具；向量分组函数仅需传 ID 和向量 | 必填（合并新候选固定传 `"candidate"`） |
| `layer` | `"source" \| "derived"` | `resolve_memory`、`merge_*`、`extract_behavior_pattern`、`derive_memories`、`review_derived_memory`、`plan_catalog_assignments` | 必填（`resolve_memory` 据此决定 `UPDATE` 下游分流） |
| `type` | `"user_profile" \| "fact" \| "experience"` | `resolve_memory`、`merge_*`、`extract_behavior_pattern`、`derive_memories`、`review_derived_memory`、目录工具 | 必填（决定字符上限、类型规范与分池） |
| `body.content` | `str` | 所有文本 / LLM 工具 | 必填（`embed_text` 由 `content + conditions` 拼接） |
| `body.conditions` | `str \| None` | `resolve_memory`、`merge_*`、`extract_behavior_pattern`、`derive_memories`、`review_derived_memory`、`plan_catalog_assignments`、`finalize_catalog_snapshot` | 可选；仅 `experience` 允许非空 |
| `body.details` | `str \| None` | `resolve_memory`、`merge_source_memories`、`cluster_topic_memories_for_merge`（过滤超长明细） | 可选；仅 `fact` 允许非空；行为/派生/复核/目录规划均**不读** |
| `from_refs` | `list[str]` | `review_derived_memory`、`merge_derived_memories` | 派生复核和跨域合并的候选证据回退需要传入 |
| `derive_mode` | `"in_domain" \| "cross_domain" \| None` | `merge_derived_memories`、`review_derived_memory` | 仅派生合并与复核必填 |
| `created_at` | `datetime`（UTC） | `merge_*`（新旧排序）、`cluster_topic_memories_for_merge`（按周分批）、`propose_topic_split`（等距抽样） | 上述工具需传；新候选缺省取 `now`，其余工具可不传 |
| `access_count`、`last_accessed_at` | `int`、`datetime \| None` | 仅 `merge_source_memories`（算引用+时间保留分） | 可选；缺省按 `0 / None` 退化为纯时间衰减 |
| `status`、`to_refs`、`invalid_reason`、`updated_at`、`source_type`、`user_id`、`source_session_ids` | — | **SDK 算法逻辑不读取**（`user_id`、`source_session_ids` 仅在抽取与写入产出候选时原样透传） | 全部由平台侧负责鉴权、活跃过滤、版本链追踪与落库 |

### 1.2 核心过程结构与目录结构

| 模型 | 核心字段 | 用途 |
| --- | --- | --- |
| `SessionMessage` | `role`（`user/assistant/tool`）、`content`；可选 `message_id`、`tool_calls`、`tool_call_id`、`tool_name` | 会话抽取输入消息 |
| `MemoryCandidate` | `layer`, `type`, `source_type`, `user_id`, `derive_mode`, `body`, `source_session_ids`, `from_refs` | 抽取/写入/派生产出的待消解候选（`derived` 仅 `user_profile/experience` 且 `from_refs` 非空） |
| `DreamSourceGroup` | `derive_mode`, `target_types`, `sources: list[str]` | 同域/跨域聚类产出的证据组 |
| `CatalogWorkTree` | `baseline_snapshot_id`, `domains`, `topics`, `new_topic_ids`, `grown_topic_ids` | 目录整理期间显式传入/传出的可序列化工作树 |
| `CatalogSnapshot` | `snapshot_id`, `user_id`, `domains: list[CatalogDomain]`, `topics: list[CatalogTopic]`, `unassigned_ids`, `created_at` | 两级目录快照（领域 → 主题），全量无重无漏覆盖活跃记忆 |

### 1.3 LLM 回调与运行钩子

下面是协议摘要，实际接入从 `aidev_memory` 导入，无需重复定义。

```python
@dataclass(frozen=True)
class LLMRequest:
    prompt_name: str      # 13 个任务模板名之一，供平台按任务路由模型预设
    system_prompt: str    # 系统指令（已展开类型规范与长度约束）
    user_prompt: str      # 结构化输入（使用局部短句柄，不暴露真实 UUID）

LLMInvoker = Callable[[LLMRequest], str]  # 单次同步请求，底层 max_retries=0，失败直接抛异常

@dataclass(frozen=True)
class RuntimeHooks:
    check_cancelled: Callable[[], None] | None = None
    fatal_exceptions: tuple[type[BaseException], ...] = ()
    map_ordered: Callable[[Callable[[T], R], list[T], int], list[R]] | None = None
    on_llm_attempt: Callable[[LLMAttempt], None] | None = None  # 报任务名/次数/耗时/字节/状态/raw_valid/fallbacks_applied，不报原文
```

- `AlgorithmConfig` 默认 `max_retries=2`（含首次共 3 次机会）、`retry_backoff_seconds=0.0`（设为正值时按失败次数线性退避）、`max_concurrency=1`。多批会话并行由宿主提供 `map_ordered`，应按输入顺序返回。`prompt_language` 可选 `zh` 或 `en`。
- `LLMError.last_error` 保存最后一次调用或校验异常。`LLMAttempt.attempt` 从 1 开始，`status` 为 `succeeded` 或 `failed`；`prompt_bytes` 按 system 和 user 文本 UTF-8 字节总数计算。`raw_valid` 只在未经修复且校验通过时为真。指标回调不包含原文。
- 网络错误、JSON 解析与 Schema 校验共用 SDK 重试预算；`check_cancelled` 和 `fatal_exceptions` 原样上抛，不重试、不降级。
- 合法空结果（`[]` / `null`）与调用失败严格分离；两层兜底与重试耗尽边界见 **2.3 节**。

---

## 二、SDK 函数

全量函数统一采用 **`<动词>_<明确对象>`** 命名。11 个工具可调用模型，6 个工具只做本地计算。正式 `memory_id` 与版本由平台在事务中生成。

> **不在本版 SDK 实现的部分**：`memory_update`（单条直接更新/失效）与 `memory_search` / `catalog_browse` / `memory_read`（记忆检索与读取）由平台直接实现。
> **跨域范围澄清**：行为提取与跨域碰撞**仅针对 `experience` 源记忆**，`fact` 与 `user_profile` 跳过行为提取，仅参与同域聚类（`cluster_in_domain_sources`）。

### 2.1 函数总览表

| 分组 | # | SDK 函数名 | 原 Core 对应 | LLM | 功能说明 |
| --- | --- | --- | --- | --- | --- |
| **会话与写入** | 1 | `extract_session_memories` | `preprocess_session` + `extract_session_memories` | 是 | 清洗脱敏会话消息、按轮次/字数封批并抽取候选源记忆 |
| | 2 | `write_memory` | `memory_write` | 可选 | 校验结构化写入或从纯文本规范化抽取候选源记忆 |
| **消解与合并** | 3 | `resolve_memory` | `memory_resolve` | 是 | 按层级（`source`/`derived`）比对同层同类 Top-K，判定 `ADD/UPDATE/SKIP` |
| | 4 | `merge_source_memories` | `source_memory_merge` | 是 | 无损合并记忆为 1 条或 0..N 条源草稿（供 `source` 消解、手动合并、主题压缩） |
| | 5 | `merge_derived_memories` | `derive_memory_merge` | 是 | 合并同类型派生记忆并重选精简支撑源（供 `derived` 消解） |
| **行为、聚类、派生与复核** | 6 | `extract_behavior_pattern` | `extract_behavior_pattern` | 是 | 仅为 `experience` 源提炼去领域化行为模式短句 |
| | 7 | `cluster_in_domain_sources` | `dream_cluster_in_domain` | 否 | 对全类型活跃源做两阶段同域正文聚类分组 |
| | 8 | `cluster_cross_domain_experiences` | `dream_cluster_cross_domain` | 否 | 仅对 `experience` 源做跨域行为碰撞分组 |
| | 9 | `derive_memories` | `dream_derive` | 是 | 从单组活跃源归纳派生记忆候选（不内部消解） |
| | 10 | `review_derived_memory` | `dream_review` | 是 | 源失效后两阶段复核下游活跃派生记忆 |
| **目录整理与渲染** | 11 | `cluster_memories_for_catalog` | `catalog_build._cluster_batches` | 否 | 对待归类记忆分池聚类分批，供目录规划 |
| | 12 | `plan_catalog_assignments` | `catalog_build._plan_batch` | 是 | 为单批记忆规划两级目录归属并补新节点初始摘要 |
| | 13 | `cluster_topic_memories_for_merge` | `catalog_build._compact_topic` | 否 | 对超限主题内高相似记忆按自然周聚类分批，供合并压缩 |
| | 14 | `propose_topic_split` | `catalog_build._split_topic` | 是 | 判断超限主题是否拆分为两个同级兄弟主题并输出原型 |
| | 15 | `assign_split_topic_members` | `catalog_build._split_topic` | 否 | 按原型向量相似度将主题全员分配到两个子主题 |
| | 16 | `finalize_catalog_snapshot` | `catalog_update`（收窄） | 按需 | 删空节点、按需刷新摘要并校验输出两级目录快照 |
| | 17 | `render_catalog_summary` | `catalog_render` | 否 | 按 UTF-8 字节预算 6 级渐进降级渲染常驻目录摘要 |

### 2.2 逐函数输入、处理流程与输出

> 带 LLM 函数均接收通用末尾参数 `config: AlgorithmConfig, *, llm: LLMInvoker, hooks: RuntimeHooks | None = None`（下文省略）。向量参数统一为 `dict[str, list[float]]`。

#### A. 会话与写入

1. **`extract_session_memories`**（Prompt：`extract_session_memories`）
   - **输入**：`session_id`、`session_date`（`YYYY-MM-DD | None`）、`messages: Sequence[SessionMessage]`、`trigger_reason`（`turn_threshold | char_threshold | idle_timeout | import_end | manual`）、`user_id`（透传）、可选 `history / internal_message_ids / memory_tool_names / no_detail_message_ids / redact_text / elapsed_idle_seconds`。
   - **流程**：过滤内部消息与记忆工具回执 → 凭据脱敏与裁剪（保护 `user` 原文）→ 按完整用户轮次切批并滚动附带最近 5 轮历史 → 逐批（多批可走 `hooks.map_ordered`）调 LLM 抽取并逐条校验、脱敏截断 `fact.details`、补 `source_session_ids=[session_id]`。
   - **输出**：`SessionExtractResult(candidates: list[MemoryCandidate], consumed_message_ids: list[str], remaining_messages: list[SessionMessage])`（未满阈值的尾部消息由平台保留）。

2. **`write_memory`**（指定 `type` 无 LLM；`type=None` 走 Prompt：`extract_write_memories`）
   - **输入**：`user_id`、`content`；可选 `type / details / conditions / write_date / source_session_ids`。
   - **流程**：指定 `type` 时校验字段归属、对正文和条件做软截断、对 `fact.details` 脱敏并截断，返回 1 条。平台应在传入结构化正文和条件前完成敏感信息过滤。`type=None` 时拒绝非空 `details/conditions`，正文脱敏后调 LLM 拆解规范化。
   - **输出**：`list[MemoryCandidate]`（0..N 条 `layer="source", source_type="user_write"`）。

#### B. 消解与合并

3. **`resolve_memory`**（Prompt：`memory_resolve`）
   - **输入**：`candidate`（**须明确 `layer ∈ {"source", "derived"}`**，读 `layer, type, body`）、`candidate_vector`、`recalled_matches`（平台按同桶、**同层**、同类型召回并过滤后的活跃 Top-K，读 `memory_id, layer, type, body`）、`match_vectors`。
   - **流程**：平台校验归属，SDK 校验同层同类 → 归一化全等直 `SKIP` → 两侧向量可用时按 `cos >= resolve_min_sim (0.50)` 过滤，缺向量时保留给模型判断 → 无候选直 `ADD`；否则短句柄调 LLM 判定并校验目标在召回集内。
   - **输出**：`ResolveDecision(action: "ADD" | "UPDATE" | "SKIP", target_memory_id: str | None)`。
   - **`UPDATE` 按 `candidate.layer` 下游分流**：
     - `source` → 调 `merge_source_memories(..., target_type=candidate.type)`，落库后 `from_refs=[target.memory_id]`；
     - `derived` → 平台补取双方活跃支撑源并集（跨域补双向量）→ 调 `merge_derived_memories` 合并正文并重选 `from_refs`，落库并更新支撑源 `to_refs`。

4. **`merge_source_memories`**（Prompt：`source_memory_merge`）
   - **输入**：`items: Sequence[tuple[str, MemoryItem | MemoryCandidate]]`（≥2 条，读 `layer, type, body, created_at`，可选 `access_count, last_accessed_at`）、可选 `target_type / allowed_types / now`。两类合并均用 `("candidate", cand)` 表示尚未入库的新候选。
   - **流程**：按 `created_at` 升序排列并算保留分 → 调 LLM 合并 → 校验类型、`from_refs` ≥2 且跨条互斥 → 处理 `fact.details`。
   - **输出**：`list[MergedSourceDraft]`（含 `type, body, from_refs`；指定 `target_type` 返回 1 条，未指定返回 0..N 条）。

5. **`merge_derived_memories`**（Prompt：`derive_memory_merge`）
   - **输入**：`target_type`（`user_profile | experience`）、`derive_mode`、`items`（≥2 条同类型派生，读 `layer, type, body, created_at`）、`candidate_sources`（双方活跃支撑源并集，读 `memory_id, type, body.content, body.conditions`）、跨域时加传 `behavior_vectors` 与 `content_vectors`、可选 `min_sources / now`。
   - **流程**：校验活跃源数 `>= min_sources` → 调 LLM 合并正文并重选精简 `from_refs` → 跨域复验双阈值，不达标则回退到候选自身达标的 `from_refs`。
   - **输出**：`MergedDerivedDraft(body: MemoryBody, from_refs: list[str])`。

#### C. 行为提取、独立聚类、派生与复核

6. **`extract_behavior_pattern`**（Prompt：`extract_behavior_pattern`）
   - **输入**：`source`（活跃 `experience` 源，读 `memory_id, layer, type, body.content, body.conditions`）。
   - **流程**：校验 `layer=="source"` 且 `type=="experience"` → 调 LLM 提炼去领域化行为短句 → 长度校验。
   - **输出**：`BehaviorDraft(memory_id: str, behavior_pattern: str | None)`。

7. **`cluster_in_domain_sources`**（纯计算，位于 `clustering/`）
   - **输入**：`seed_memory_ids`（全类型活跃源种子）、`pool_vectors`（平台按种子召回 Top-50 合并后的局部候选池正文向量）。
   - **流程**：余弦 DBSCAN 粗聚（`≥0.55`）→ 簇 `>12` 收紧（`≥0.65`）细分并归并噪声 → 保留含种子的簇 → 簇内去重（`≥0.92`）并截断至 `≤20` 条。
   - **输出**：`list[DreamSourceGroup]`（`derive_mode="in_domain"`, `target_types=["user_profile", "experience"]`, `len(sources)>=2`）。

8. **`cluster_cross_domain_experiences`**（纯计算，位于 `clustering/`）
   - **输入**：`seed_memory_ids`（仅活跃 `experience` 源）、`seed_neighbors`（每个种子的行为 Top-50 活跃 `experience` 近邻 ID）、`behavior_vectors`、`content_vectors`。
   - **流程**：对 `(seed, neighbor)` 满足 `cos(behavior) > 0.70` 且 `cos(content) < 0.60` 连无向边 → 提取连通分量 → 按行为相似度截取 `≤20` 条。
   - **输出**：`list[DreamSourceGroup]`（`derive_mode="cross_domain"`, `target_types=["experience"]`, `len(sources)>=2`）。

9. **`derive_memories`**（Prompt：`dream_derive`）
   - **输入**：`group: DreamSourceGroup`、`sources`（对应活跃源，读 `memory_id, type, body.content, body.conditions`）、`user_id`（透传）、可选 `min_sources`。
   - **流程**：校验门槛（`≥2`）与类型约束 → 短句柄调 LLM 归纳 → 逐条校验正文与证据数（违规单条剔除）→ 还原真实 `from_refs`。
   - **输出**：`list[MemoryCandidate]`（0..N 条 `layer="derived", source_type="auto_dream"`，不内部消解）。

10. **`review_derived_memory`**（Prompt：`dream_review`，仅 `UPDATE` 追加 `dream_review_rewrite`）
    - **输入**：`derived`（读 `memory_id, layer, type, derive_mode, from_refs, body.content, body.conditions`）、`eligible_sources`（平台沿 `updated/merged` 链追溯的活跃源，读 `memory_id, type, body.content, body.conditions`）、跨域时加传 `behavior_vectors` 与 `content_vectors`。
    - **流程**：前置校验数量门槛与跨域双阈值（不达标直判 `INVALIDATE`）→ 阶段一调 LLM 判定 → 后端复验选中证据（不足转 `INVALIDATE`）→ 仅 `UPDATE` 调阶段二改写。
    - **输出**：`ReviewPlan(action: "RETAIN" | "UPDATE" | "INVALIDATE", selected_from_refs: list[str], replacement_body: MemoryBody | None, reason: str)`。

#### D. 目录整理与常驻渲染

11. **`cluster_memories_for_catalog`**（纯计算，位于 `clustering/`）
    - **输入**：`pending_records`（待归类活跃记忆，读 `memory_id, type`）、`vectors`（正文向量）。
    - **流程**：拆普通池（`fact/experience`）与画像池（`user_profile`）→ 各池余弦 DBSCAN（`≥0.50`）→ 大簇按质心降序切批（`≤8` 条），孤立点贪心打包，缺向量顺切，零丢弃。
    - **输出**：`CatalogPlanBatches(ordinary_batches: list[list[str]], profile_batches: list[list[str]])`。

12. **`plan_catalog_assignments`**（Prompt：`catalog_update_plan`，新节点按需 `catalog_update_topic / domain`）
    - **输入**：`tree: CatalogWorkTree`、`pool: "ordinary" | "profile"`、`batch_records`（读 `memory_id, layer, type, body.content, body.conditions`）、可选 `candidate_topic_ids`（超 `18000B` 时平台召回的 Top-30 候选主题）。
    - **流程**：构造当前池目录树（超预算先裁剪骨架，仍超二分拆批）→ 调 LLM 归类（画像固定入唯一画像域）→ 归一化名称去重复用 → 为新节点补初始摘要供下批引用。
    - **输出**：`CatalogPlanStepResult(tree: CatalogWorkTree, unassigned_ids: list[str])`。

13. **`cluster_topic_memories_for_merge`**（纯计算，位于 `clustering/`）
    - **输入**：`topic_records`（单个超限主题活跃成员，读 `memory_id, body.details, created_at`）、`vectors`（正文向量）。
    - **流程**：跳过 `len(details) > 0.6 × fact_details_max_chars` 的长明细项 → 余弦 DBSCAN（`≥0.80`）→ 簇内按时间升序并优先保持 ISO 自然周连续切分为 `2..12` 条的批次。
    - **输出**：`list[list[str]]`（待合并 `memory_id` 批次）。

14. **`propose_topic_split`**（Prompt：`catalog_split_topic`）
    - **输入**：`topic_name`、`topic_records`（读 `memory_id, type, body.content, created_at`）、`sibling_topic_names`。
    - **流程**：按 `created_at` 等距抽样最多 25 条（正文截短至 180 字）→ 调 LLM 判断是否同级二分 → 校验不与兄弟主题重名。
    - **输出**：`TopicSplitDecision(split: bool, topic_a: TopicSpec | None, topic_b: TopicSpec | None)`（`TopicSpec` 含 `name, summary`）。

15. **`assign_split_topic_members`**（纯计算，位于 `clustering/`）
    - **输入**：`member_ids`、`member_vectors`、`prototype_a`、`prototype_b`（平台对两原型的 `name + "\n" + summary` 编码所得）。
    - **流程**：按余弦相似度将全员就近归入 A/B（缺向量归 A）→ 校验两组均 `>= 10` 条。
    - **输出**：`TopicSplitAssignment(accepted: bool, group_a: list[str], group_b: list[str])`。

16. **`finalize_catalog_snapshot`**（Prompt：按需 `catalog_update_topic / domain`）
    - **输入**：`tree: CatalogWorkTree`、`user_id`、`records_by_id`（需刷新摘要的主题成员，读 `memory_id, layer, type, body.content, body.conditions`）、`unassigned_ids`、`expected_active_ids`、`baseline: CatalogSnapshot | None`。
    - **流程**：删空节点 → 自底向上刷新有变更的主题/领域摘要（重试耗尽走确定性兜底）→ 校验 `topics ∪ unassigned_ids == expected_active_ids` 无重无漏 → 无变化复用 `baseline`。
    - **输出**：`CatalogSnapshotResult(snapshot: CatalogSnapshot, changed: bool)`。

17. **`render_catalog_summary`**（无 LLM）
    - **输入**：`snapshot: CatalogSnapshot | None`、可选 `ranked_domain_ids`（带 `query` 时平台按领域向量召回的排序）、`max_bytes`、`handle_map`。
    - **流程**：按 `min(max_bytes, catalog_max_bytes)` 执行 6 级渐进降级（完整摘要 → 领域全摘要+主题渐填 → 完整骨架+领域渐填 → 仅领域+渐填 → 仅领域名 → 浏览提示或空串）。
    - **输出**：`str`（严格不超过 UTF-8 字节预算）。

### 2.3 输出校验、兜底与异常约定（对齐 `output_fallbacks.py`）

格式修复、重试耗尽和合法空结果分别处理。只有成功提交后才能推进游标或清理待办。**取消检查（`check_cancelled`）与致命异常（`fatal_exceptions`）在任意层级均不重试、不降级，原样上抛。**

#### 第一层：LLM 解析与校验期兜底（全部 11 个 LLM 工具统一内置）

模型返回文本后，SDK 先走严格解析与校验；不合规时按对应任务和错误类型应用以下 11 项中的适用策略，并在 `LLMAttempt` 中记录 `fallbacks_applied`（命中任一项即 `raw_valid=False`，便于平台监控 Prompt 合规率）；修复后仍不通过才消耗重试预算：

| 类别 | 内置兜底策略 | 适用范围 |
| --- | --- | --- |
| **JSON 语法修复** | `strip_markdown_fence`（剥离 Markdown JSON 围栏）、`extract_trailing_json`（剥离前置说明提取末尾 JSON）、`append_missing_closing_brace`（补全顶层对象末尾缺失的单个 `}`） | 全部 11 个 LLM 工具 |
| **容器与结构修复** | `unwrap_singleton_list`（解包 `[{...}]`）、`wrap_list_container`（裸 `[...]` 补根键 `memories`/`assignments`）、`wrap_singleton_memory`（源合并单条裸对象 `{...}` 包为 `{"memories":[...]}`） | 全部 / 列表型工具 / `merge_source_memories` |
| **字段级容错** | `ignore_resolve_extra_keys`（忽略多余回显键 `Content`/`thought`）、`fill_review_rewrite_type`（改写省略 `type` 时回填原类型）、`ignore_empty_catalog_group`（忽略 `memory_ids: []` 空分组） | `resolve_memory` / `review_derived_memory` / `plan_catalog_assignments` |
| **长度与条目容错** | `soft_truncate_chars`（超出软字符上限时按句末/换行/空格边界软截断，不报错重试）、`drop_invalid_items`（列表输出剔除不合规单条，保留同批合法项） | 文本字段 / `extract_session_memories`、`write_memory`、`derive_memories` |

#### 第二层：重试耗尽与边界输入的返回契约（按工具分类）

| 分类 | 工具列表 | 重试耗尽 / 异常输入时的行为 | 平台侧对应动作 |
| --- | --- | --- | --- |
| **LLM 失败后做业务降级（3 个）** | `plan_catalog_assignments` | 超字节预算先裁剪骨架再二分拆批；部分分组非法时保留合法项，其余入 `unassigned_ids`；整批耗尽返回空分配 + 全量 `unassigned_ids`；新节点初始摘要耗尽走 `fallback_catalog_summary` | 继续后续批次，`unassigned_ids` 留待下轮补归类 |
| | `propose_topic_split` | 超预算或重试耗尽时降级返回 `split=False` | 跳过本次拆分，保持原主题不变 |
| | `finalize_catalog_snapshot` | 节点摘要重试耗尽走 `fallback_catalog_summary`（有旧摘要沿用旧摘要；首次创建用固定画像文案或首条成员截断）；若最终覆盖校验 `topics ∪ unassigned_ids != expected_active_ids` 仍抛 `RuntimeError` | 正常发布降级摘要快照；覆盖校验异常时放弃发布并告警 |
| **LLM 失败后必须抛异常（8 个）** | `extract_session_memories`、`write_memory`、`resolve_memory`、`merge_source_memories`、`merge_derived_memories`、`extract_behavior_pattern`、`derive_memories`、`review_derived_memory` | 校验期兜底后仍失败且重试耗尽时**直接抛异常**，不猜测结果（消解不默认 `ADD/SKIP`，复核不默认 `INVALIDATE`）。注：业务规则确定性分支不属于异常——如 `merge_derived_memories` 跨域重选 `from_refs` 不达标时回退至候选自身达标 `from_refs`；`review_derived_memory` 支撑源数量或跨域双阈值不足时确定性返回 `INVALIDATE` | 保留会话游标 / 回滚写入 / 保留后台待办队列等待退避重试（场景 10 主题压缩由平台外层捕获单批异常并跳过该批） |
| **纯计算工具（6 个）** | `cluster_in_domain_sources`、`cluster_cross_domain_experiences`、`cluster_memories_for_catalog`、`cluster_topic_memories_for_merge`、`assign_split_topic_members`、`render_catalog_summary` | 业务边界做确定性退化（空输入/不足门槛返空簇；`cluster_memories_for_catalog` 缺向量顺序打包零丢弃；`assign_split_topic_members` 子簇 `<10` 返回 `accepted=False`；`render_catalog_summary` 6 级字节降级保证 `<= max_bytes`）；程序级非法入参（向量维度不一致、非法类型枚举、`min_sources<2` 等）直接抛 `ValueError` | 按返回值继续流程；非法入参按 Bug 告警修复 |

---

## 三、场景与触发水位

下文为**平台编排伪代码**。按需从 `aidev_memory` 导入同名工具和模型；`platform.*`、`state`、`baseline`、`resolve_and_commit` 等由接入方提供，`config`、`call_llm`、`hooks` 见快速开始（实际网关需覆盖所有使用的任务）。SDK 不负责判断后台任务的优先级。

### 3.1 12 个记忆场景与触发水位总览

> 括号内为 `configs/shared/memory-lengths.yaml`（算法仓 Host/Bench 运行配置，SDK 不会读取该文件）对 `AlgorithmConfig` 默认值的覆写。后台场景 `7 → 8 → 9&10 → 11` 按 **① → ② → ③ → ④** 严格优先级单桶串行排空。

| 类别 | # | 记忆场景 | 触发水位 / 调度优先级 | 对应 SDK 工具 | 并发约束 |
| --- | --- | --- | --- | --- | --- |
| **前台（5）** | 1 | **会话记忆抽取** | 达 `10` 轮 / `14000` 字 / 空闲 `600s` / `import_end` / `manual`（带 `5` 轮历史） | `extract_session_memories` | 不同会话可并发；同桶落库串行 |
| | 2 | **记忆写入** | Agent / 用户显式调用 | `write_memory` | 同桶持互斥锁 |
| | 3 | **记忆更新与失效** | 管理页编辑 / 遗忘单条活跃记忆 | —（平台直接实现） | 同桶持互斥锁 |
| | 4 | **手动记忆整理** | 用户选中 `2..20` 条不同活跃记忆 | `derive_memories` / `merge_source_memories` | 同桶持互斥锁 |
| | 5 | **记忆检索** | Agent 检索记忆 | —（平台直接实现） | 只读可并发 |
| **后台（7）** | 6 | **记忆消解** | 场景 1/2（`source`）或 4/11（`derived`）产出候选；召回 Top-`10`、余弦 `≥0.50` | `resolve_memory` + `merge_source_memories` / `merge_derived_memories` | 同桶**严格逐条串行** |
| | 7 | **经验行为模式提取** | **后台 ①**：新增/更新活跃 `experience` 源（`fact`/`user_profile` 跳过直入就绪池） | `extract_behavior_pattern` | 单条幂等 |
| | 8 | **派生记忆复核** | **后台 ②**：任意 `source` 变为 `inactive` 触发下游活跃 `derived`（依赖未完成 ① 的延后） | `review_derived_memory` | 单条独立事务 |
| | 9 | **目录归类与快照** | **后台 ③**：任意记忆变更或有 `unassigned_ids`；每批 `≤8` 条（聚簇 `0.50`），Prompt `≤18000B` | `cluster_memories_for_catalog` → `plan_catalog_assignments` → `finalize_catalog_snapshot` | 同桶**严格串行** |
| | 10 | **超限主题治理** | **嵌入后台 ③**：单主题活跃数 `>40`（运行配置 `50`）触发压缩（`≥0.80`，每批 `2..12` 条）；仍超且同域主题 `<15`（配置 `25`）触发 1→2 拆分（子组 `≥10`） | `cluster_topic_memories_for_merge` → `merge_source_memories` → `propose_topic_split` → `assign_split_topic_members` | 同桶**严格串行** |
| | 11 | **记忆自动派生** | **后台 ④**：`ready_source_ids >= 30` 且 ①②③ 均空；同域 Top-`50`（`0.55/0.65/0.92`）、跨域 Top-`50`（行为 `>0.70` 且正文 `<0.60`）；组 `2..20` 条；结论 `from_refs >= 2` | `cluster_in_domain_sources` + `cluster_cross_domain_experiences` → `derive_memories` | 逐组派生，单条产物立即可见 |
| | 12 | **常驻目录渲染** | Agent 对话开始前；预算 `catalog_max_bytes = 8000B` | `render_catalog_summary` | 只读可并发 |

---

### 3.2 前台场景使用样例（场景 1 – 5）

#### 场景 1：会话记忆抽取
- **触发水位**：新增消息累计 `≥ 10` 个用户轮次，或渲染长度 `≥ 14000` 字符，或空闲 `≥ 600s`，或会话结束（`import_end`）/ 手动触发（`manual`）。
- `idle_timeout` 未传 `elapsed_idle_seconds` 表示宿主已确认超时。跨请求续传时应提供稳定的 `message_id`；缺省生成的临时 ID 仅在本次调用内有效。`remaining_messages` 保留未处理的原文，由宿主按原消息权限保存。
```python
res = extract_session_memories(
    session_id, session_date, new_messages, trigger_reason, user_id, config,
    history=recent_5_turns, memory_tool_names=MEMORY_TOOLS, llm=call_llm, hooks=hooks,
)
for cand in res.candidates:
    resolve_and_commit(cand)  # 见场景 6（source 分支）
# 候选全部幂等提交后，原子确认已消费 ID 并保存尾部；失败时保留原游标。
platform.commit_session_progress(session_id, res.consumed_message_ids, res.remaining_messages)
```

#### 场景 2：记忆写入
- **触发水位**：Agent 或用户显式写入即触发（传 `type` 无 LLM；不传 `type` 走 LLM 规范化抽取）。
```python
candidates = write_memory(
    user_id, content, config, type=opt_type, details=opt_details,
    conditions=opt_conditions, llm=call_llm, hooks=hooks,
)
for cand in candidates:
    resolve_and_commit(cand)  # 见场景 6（source 分支）
```

#### 场景 3：记忆更新与失效（平台直接实现，不调 SDK）
- **触发水位**：管理页单条编辑或遗忘即触发（不走消解）。
- **平台落库约定**：校验目标活跃与字段上限后单事务提交——更新时建新版本、旧版标 `inactive(updated)`（源记忆新版 `from_refs=[old_id]`，派生记忆沿用 `from_refs` 并追加支撑源 `to_refs`）；失效时旧版标 `inactive(deleted)`。若目标为 `source`，下游依赖派生入 `review_pending`（触发场景 8）。

#### 场景 4：手动记忆整理（派生或合并）
- **触发水位**：用户选中 `2..20` 条互不重复的活跃记忆，按 `invalidate_sources` 分流：
```python
if not invalidate_sources:  # 手动派生：保留原记忆
    sources = platform.expand_to_unique_active_sources(user_id, selected_ids)
    if len(sources) >= config.dream_min_sources:  # 至少 2 条不同活跃源
        group = DreamSourceGroup(derive_mode="in_domain", target_types=["user_profile", "experience"],
                                 sources=[s.memory_id for s in sources])
        for cand in derive_memories(group, sources, user_id, config, llm=call_llm, hooks=hooks):
            resolve_and_commit(cand)  # 见场景 6（derived 分支）
else:                       # 手动合并：前台限定同类型，先预览后落库
    drafts = merge_source_memories(platform.pair_items(selected_ids), config,
                                   allowed_types=[same_type], llm=call_llm, hooks=hooks)
    if user_confirmed(drafts):  # 仅将草稿实际引用的旧项标为 inactive(merged)
        platform.commit_merge_drafts(user_id, drafts)
```

#### 场景 5：记忆检索（平台直接实现，不调 SDK）
- **触发水位**：Agent 发起记忆检索时直接调用平台现有检索方案，不调用独立 SDK 检索工具。

---

### 3.3 后台场景使用样例（场景 6 – 12）

#### 场景 6：记忆消解（共用子流程 `resolve_and_commit`，区分 `source` / `derived`）
- **触发水位**：每次产出新候选即逐条串行执行；按 `cand.embed_text` 同层同类 Dense 召回 Top-`10`、余弦 `≥ 0.50` 过滤（归一化全等免 LLM 直 `SKIP`，无达标项免 LLM 直 `ADD`）。
```python
def resolve_and_commit(cand: MemoryCandidate) -> None:
    cand_vec = platform.embed([cand.embed_text])[0]
    matches, match_vecs = platform.recall_same_layer_type(user_id, cand.layer, cand.type, cand_vec, top_k=10)
    dec = resolve_memory(cand, cand_vec, matches, match_vecs, config, llm=call_llm, hooks=hooks)

    if dec.action == "ADD":
        platform.commit_add(user_id, cand)
    elif dec.action == "UPDATE":
        target = next(m for m in matches if m.memory_id == dec.target_memory_id)
        if cand.layer == "source":  # 源记忆更新分流
            (draft,) = merge_source_memories([(target.memory_id, target), ("candidate", cand)],
                                             config, target_type=cand.type, llm=call_llm, hooks=hooks)
            platform.commit_update_source(user_id, target, draft.body, cand.source_session_ids)
        else:                       # 派生记忆更新分流：补取双方活跃支撑源并集并重选 from_refs
            srcs, b_vecs, c_vecs = platform.load_active_sources_union(user_id, target.from_refs, cand.from_refs)
            draft = merge_derived_memories(cand.type, cand.derive_mode or target.derive_mode,
                                           [(target.memory_id, target), ("candidate", cand)], srcs,
                                           config, behavior_vectors=b_vecs, content_vectors=c_vecs, llm=call_llm, hooks=hooks)
            platform.commit_update_derived(user_id, target, draft.body, draft.from_refs)
```

> **后台 Worker 调度规则**：单桶持维护锁，先消费变更事件并刷新 `memory / behavior` 索引，再按 **① 场景 7 → ② 场景 8 → ③ 场景 9 & 10 → ④ 场景 11** 严格优先级挑选 1 个任务执行并持久化检查点；单任务失败隔离记录，继续推进其他无关待办。

#### 场景 7（后台优先级 ①）：经验行为模式提取
- **触发水位**：新增或更新活跃 `source` 且 `type == "experience"` 时入 `behavior_pending`（`fact`、`user_profile` 直接跳过进入 `ready_source_ids`）。
```python
draft = extract_behavior_pattern(exp_record, config, llm=call_llm, hooks=hooks)
vec = platform.embed([draft.behavior_pattern])[0] if draft.behavior_pattern else None
platform.save_behavior_and_index(user_id, draft, vec)  # 空结果也保存防重抽
platform.mark_ready(user_id, exp_record.memory_id)     # 转入 ready_source_ids
```

#### 场景 8（后台优先级 ②）：派生记忆复核
- **触发水位**：任意 `source` 变为 `inactive`（`updated / merged / deleted`）时，依赖它的活跃 `derived` 入 `review_pending`（若其依赖项仍在 `behavior_pending` 则延后）。
- 跨域复核和派生合并校验证据时，`behavior_vectors` 与 `content_vectors` 必须同时传入。未加载时传 `None` 会报错；空映射表示已完成查询且没有有效向量，不能用来代替查询失败。
```python
# 平台沿 derived.from_refs 的 updated/merged 双向版本链 BFS 追溯活跃后继（遇 deleted 停止）
eligible = platform.trace_eligible_active_sources(user_id, derived)
b_vecs, c_vecs = platform.load_cross_vectors_if_needed(user_id, derived, eligible)
plan = review_derived_memory(derived, eligible, config,
                             behavior_vectors=b_vecs, content_vectors=c_vecs, llm=call_llm, hooks=hooks)
platform.commit_review(user_id, derived, plan)  # RETAIN 刷 from_refs / UPDATE 建新版 / INVALIDATE 置失效
```

#### 场景 9 & 10（后台优先级 ③）：目录归类与快照 + 超限主题治理
- **场景 9 触发水位**：任意记忆新增/更新/失效或存在未归类 `unassigned_ids`（或全量 `rebuild`）；分批 `≤ 8` 条（聚类阈值 `0.50`），单批 user 消息 `≤ 18000B`（超限时召回 Top-`30` 候选主题）。增量的 `pending` 包含上轮仍活跃的未归类记忆；全量时包含所有活跃记忆。
- **场景 10 触发水位**：目录归类后、发布快照前，单主题活跃数 `> 40`（运行配置 `50`；增量模式仅检查本轮新增落位主题）→ 先压缩（余弦 `≥ 0.80`，按自然周每批 `2..12` 条）→ 压缩后仍超阈值且同域主题数 `< 15`（运行配置 `25`）时同级 1→2 拆分（两组均 `≥ 10` 条才生效，不建三级目录）。
```python
# 步骤 1：增量从基线剔除失效成员，全量重建从空树开始。
baseline = platform.get_latest_catalog(user_id)
pending, p_vecs, expected_ids, removed_ids = platform.prepare_catalog_inputs(user_id, mode, changed_ids)
tree = CatalogWorkTree() if mode == "rebuild" else CatalogWorkTree.from_snapshot(baseline, removed_ids=removed_ids)
batches = cluster_memories_for_catalog(pending, p_vecs, config)
unassigned = []
for pool, groups in (("ordinary", batches.ordinary_batches), ("profile", batches.profile_batches)):
    for ids in groups:
        step = plan_catalog_assignments(tree, pool, platform.get_items(user_id, ids), config,
                                        candidate_topic_ids=platform.recall_topics_if_large(user_id, tree, ids),
                                        llm=call_llm, hooks=hooks)
        tree, unassigned = step.tree, unassigned + step.unassigned_ids

# 步骤 2：超限主题先压缩，仍超限再拆分。
oversized = tree.oversized_topics(config.catalog_topic_compact_threshold, mode) if config.catalog_topic_govern_enabled else []
for topic in oversized:
    recs, vecs = platform.load_topic_members_and_vectors(user_id, topic.memory_ids)
    for merge_ids in cluster_topic_memories_for_merge(recs, vecs, config):
        try:
            drafts = merge_source_memories(platform.pair_items(merge_ids), config,
                                           allowed_types=topic.allowed_merge_types, llm=call_llm, hooks=hooks)
        except LLMError:
            platform.record_failed_merge(merge_ids)
            continue
        added, removed = platform.commit_merge_drafts(user_id, drafts)
        tree.replace_topic_members(topic.topic_id, removed=removed, added=added)
        expected_ids = (expected_ids - set(removed)) | set(added)
    if topic.size > config.catalog_topic_compact_threshold and tree.can_split(topic, config.catalog_domain_max_topics):
        recs, vecs = platform.load_topic_members_and_vectors(user_id, topic.memory_ids)
        split = propose_topic_split(topic.name, recs, tree.sibling_names(topic), config, llm=call_llm, hooks=hooks)
        if split.split:
            pa, pb = platform.embed([split.topic_a.embed_text, split.topic_b.embed_text])
            assign = assign_split_topic_members(topic.memory_ids, vecs, pa, pb)
            if assign.accepted:
                tree.apply_topic_split(topic.topic_id, split.topic_a, assign.group_a, split.topic_b, assign.group_b)

# 步骤 3：删空节点、按需刷新摘要并按基线 CAS 发布。
res = finalize_catalog_snapshot(tree, user_id, platform.load_summary_items(user_id, tree),
                                unassigned, expected_ids, baseline=baseline, config=config, llm=call_llm, hooks=hooks)
if res.changed:
    platform.publish_catalog_cas(user_id, expected_baseline=baseline, snapshot=res.snapshot)
```

#### 场景 11（后台优先级 ④）：记忆自动派生（同域 + 跨域）
- **触发水位**：`len(ready_source_ids) >= 30`（`dream_trigger_distinct_sources`）且无 ①②③ 待办；同域召回 Top-`50`（粗聚 `0.55` / 簇 `>12` 细分 `0.65` / 去重 `0.92` / 组 `2..20` 条）；跨域仅针对 `experience` 源召回 Top-`50`（行为 `>0.70` 且正文 `<0.60` / 组 `2..20` 条）；每条派生结论 `from_refs >= 2`。
```python
seeds = sorted(state.ready_source_ids)
groups = cluster_in_domain_sources(seeds, platform.recall_in_domain_vectors(user_id, seeds, top_k=50), config)
exp_seeds = platform.filter_active_experience_ids(user_id, seeds)
nbrs, b_vecs, c_vecs = platform.recall_cross_domain_vectors(user_id, exp_seeds, top_k=50)
groups += cluster_cross_domain_experiences(exp_seeds, nbrs, b_vecs, c_vecs, config)

for group in groups:
    for cand in derive_memories(group, platform.get_items(user_id, group.sources), user_id, config, llm=call_llm, hooks=hooks):
        resolve_and_commit(cand)          # 见场景 6（derived 分支）
        platform.flush_memory_index(user_id)  # 即时投影供后续分组消解去重
platform.consume_dream_seeds(user_id, seeds)
```

#### 场景 12：常驻目录渲染
- **触发水位**：Agent 对话开始前或每轮组装上下文时触发；输出严格受 `catalog_max_bytes = 8000B` 控制。
```python
snapshot = platform.get_latest_catalog(user_id)
ranked_domains = platform.rank_domains_by_query(user_id, snapshot, query) if query else None
handles = ToolHandleMap()  # 由平台在同会话、同桶内复用，不跨用户共享
catalog_text = render_catalog_summary(snapshot, config, ranked_domain_ids=ranked_domains, max_bytes=8000,
                                      handle_map=handles)
```

---

## 附：平台事务与验收红线

1. **原子提交与冲突保护**：正式 `memory_id` 与时间戳由平台生成；新版本、旧版 `status/invalid_reason`、`from_refs/to_refs` 双向引用、幂等回执与索引待办须同事务提交，提交前复验权限、活跃态与目录基线。
2. **契约对齐**：以合成样本 + 固定 `now` + 按请求内容匹配的假 `LLMInvoker` 回放，验证候选、消解动作、合并正文、引用、聚类分组与目录快照。平台接入另行验证事务幂等、取消不落库和冲突处理。

## 4. 协作边界、评审门禁与版本发布

### 4.1 独立版本与解耦发版

- 本包已排除在仓库根 `make release_versions VERSION=...` 批量升版之外，避免与 `aidev-agent` / 模板强绑定。
- 单独升版命令（在仓库根目录执行）：

```bash
make release_versions aidev_memory_version=0.0.1rc2
```

- 对应脚本 `scripts/update_versions.py --aidev-memory-version <version>` 仅同步更新 `src/plugins/aidev_memory/pyproject.toml` 与 `src/plugins/aidev_memory/aidev_memory/__init__.py` 中的 `__version__`。
- 发布走独立 CI 流水线（测试 → 构建 wheel → 归档 → 按开关发布），基线版本与 `rc` 预发布号独立递增，平台侧按精确版本号升级与按版本号快速回退止血。

### 4.2 两档评审门禁

1. **纯策略与 Prompt 迭代**（不改动工具与回调签名、不破坏持久化模型字段与枚举兼容）：
   - 算法侧自主评审、合入并触发独立发包；通过离线基准测试与单测门禁即可。
2. **契约与持久化模型变更**（修改工具或回调签名、增删/改名持久化字段或状态枚举）：
   - 须**算法 + 平台工程联合评审**，遵守向后兼容两步发布（先兼容旧字段/签名，待平台适配升级后再清理）；
   - 须通过平台侧安装真实 wheel 的 SDK 契约回归测试。

### 4.3 权责闭环

- **效果质量**：召回率、抽取准确率、去重/合并质量、Dream 派生价值与 Prompt 策略由算法侧负责。
- **线上 SLA 与治理**：延迟、可用性、租户/桶隔离、全量审批、配额/成本闸门与故障回退由平台工程负责；异常时平台优先按包版本回退止血，再协同定位算法问题。

---

## 5. 本地开发与验证

```bash
cd src/plugins/aidev_memory

# 安装开发依赖（Python >= 3.11）
make init

# 代码检查与格式校验
make lint

# 运行单元测试（Mock 模型、合成向量与零框架依赖 AST 守卫）
make test

# 构建 sdist 与 wheel 产物
make build
```
