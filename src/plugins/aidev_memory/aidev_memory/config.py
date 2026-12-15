"""这里集中定义算法的阈值和长度预算。宿主加载记忆配置时会校验参数组合，再把同一份配置传给抽取、消解、归类和派生。"""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PromptLanguage = Literal["zh", "en"]
PROFILE_DOMAIN_NAMES = {"zh": "用户画像", "en": "User Profile"}

Positive = Annotated[int, Field(gt=0)]
NonNegative = Annotated[int, Field(ge=0)]
Cosine = Annotated[float, Field(ge=-1, le=1)]


# 每个运行环境（host.yaml / bench.yaml / bench-idc.yaml）可按需覆盖这些默认值。
class AlgorithmConfig(BaseModel):
    """单次计算的不可变配置，校验数值范围和跨字段预算。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    # 运行参数只控制调用，不改变模型任务和持久化字段。
    max_retries: NonNegative = 2
    retry_backoff_seconds: Annotated[float, Field(ge=0)] = 0.0
    max_concurrency: Positive = 1

    # ── 一、Prompt 语言与各字段字符/字节上限 ───────────────────────────────────────
    # 提示词语言（zh / en），决定加载 prompts/<lang>/ 模板及画像固定域名等固定文案。
    prompt_language: PromptLanguage = "zh"
    # user_profile 正文最大字符数；注入 memory_types、工具 schema 与写入/消解/派生/合并校验。
    profile_content_max_chars: Positive = 300
    # fact 正文最大字符数；注入 memory_types、工具 schema 与写入/消解/合并校验。
    fact_content_max_chars: Positive = 1200
    # experience 正文最大字符数；注入 memory_types、工具 schema 与写入/消解/派生/合并校验。
    experience_content_max_chars: Positive = 2000
    # fact.details（原文明细/代码/报错片段）最大字符数；用于 memory_types、写入与更新截断。
    fact_details_max_chars: Positive = 4000
    # experience.conditions（经验适用条件）最大字符数；用于 memory_types、写入与派生校验。
    experience_conditions_max_chars: Positive = 400
    # 目录领域/主题名称最大字符数（须至少能容纳固定画像域名）；注入 catalog_update_topic/domain。
    catalog_name_max_chars: Annotated[int, Field(ge=max(map(len, PROFILE_DOMAIN_NAMES.values())))] = 24
    # 目录领域/主题摘要最大字符数；注入 catalog_update_topic/domain。
    catalog_summary_max_chars: Positive = 120
    # dream_review 复核理由（reason）最大字符数；注入 dream_review Prompt 并校验输出。
    reason_max_chars: Positive = 300
    # extract_behavior_pattern 输出行为模式短句的最大字符数（仅用于 experience 源记忆）。
    behavior_pattern_max_chars: Positive = 300
    # 字符上限软截断倍率：模型输出 <= 上限*倍率 原样保留，超出则按词/句边界软截断，不报错重试（默认 1.5）。
    char_limit_soft_multiplier: Annotated[float, Field(ge=1.0)] = 1.5
    # catalog_update_topic / catalog_update_domain 发送给模型的 user 消息 UTF-8 字节上限。
    catalog_prompt_max_bytes: Positive = 18000

    # ── 二、会话预处理、渲染裁剪与封批窗口（session_extract.preprocess_session） ────
    # 会话按完整用户轮次切批。正文上限按字符计算，工具回执的头尾截取按 UTF-8 字节计算。
    # 触发自动封批的最小新增用户轮次数。
    batch_turn_threshold: Positive = 10
    # 触发自动封批的单批渲染最大字符数；单轮本身超限时独立成批。
    extract_max_chars: Positive = 14000
    # 会话空闲超时封批门槛（秒），用于 idle_timeout 触发时决定是否封存尾批。
    batch_idle_seconds: Positive = 600
    # 冻结批次附带的历史上下文轮数（仅作指代消解参考，不重复抽取）。
    history_turn_window: NonNegative = 5
    # 渲染超长助手消息时保留的头部字符数。
    assistant_head_chars: NonNegative = 3000
    # 渲染超长助手消息时保留的尾部字符数。
    assistant_tail_chars: NonNegative = 3000
    # 渲染助手工具调用参数 JSON 时的最大字符数，超长截断并加省略号。
    tool_args_max_chars: Positive = 600
    # 渲染工具回执正文的最大 UTF-8 字节数；超出时按下方 head/tail 字节数保留首尾。
    tool_result_max_bytes: Positive = 2048
    # 超长工具回执保留的头部 UTF-8 字节数（须满足 head + tail <= tool_result_max_bytes）。
    tool_result_head_bytes: NonNegative = 1024
    # 超长工具回执保留的尾部 UTF-8 字节数（须满足 head + tail <= tool_result_max_bytes）。
    tool_result_tail_bytes: NonNegative = 512

    # ── 三、写入消解 ──────────────────────────────────────────────
    # memory_resolve 同层同类型 Dense 召回用于重复/更新判定的最大候选条数。
    resolve_top_k: Positive = 10
    # memory_resolve 触发 LLM 判定的候选正文向量余弦相似度下限（低于该值的无关候选直接过滤）。
    resolve_min_sim: Cosine = 0.50
    # ── 四、行为模式提取与 Dream 同域/跨域派生参数 ───────────────────────────────
    # dream_cluster_in_domain 每个种子在正文 Dense 索引中的最大近邻召回数。
    dream_recall_top_k: Positive = 50
    # dream_cluster_cross_domain 每个经验种子在行为 Dense 索引中的最大近邻召回数。
    dream_cross_ann_top_k: Positive = 50
    # 同域两阶段 DBSCAN 粗聚类正文余弦相似度下限（阶段 1，对齐 Hy-Memory 默认 0.55）。
    dream_in_domain_sim_threshold: Cosine = 0.55
    # 同域大簇二次细分正文余弦相似度下限（阶段 2，单簇超阈值时收紧至 0.65 防止链式漂移）。
    dream_in_domain_refine_sim_threshold: Cosine = 0.65
    # 触发阶段 2 细分的粗簇条数门槛（严格大于该值时触发，默认 12）。
    dream_in_domain_refine_min_size: Positive = 12
    # 同域簇内近重复折叠余弦阈值（两条记忆正文余弦 >= 该值时只保留 1 条代表，默认 0.92）。
    dream_in_domain_dedup_sim_threshold: Cosine = 0.92
    # 同域 DBSCAN 核心点邻域最少样本数（含自身，默认 2 与 dream_min_sources 对齐，可调高至 3/4）。
    dream_in_domain_min_samples: Positive = 2
    # 跨域碰撞与跨域复核的行为向量余弦下限（两条经验源的行为向量相似度须严格大于该值）。
    dream_cross_behavior_min_sim: Cosine = 0.70
    # 跨域碰撞与跨域复核的正文向量余弦上限（两条经验源的正文向量相似度须严格小于该值，保证不同领域）。
    dream_cross_content_max_sim: Cosine = 0.60
    # 同域聚类单个种子组允许包含的最大源记忆条数。
    dream_in_domain_max_group_size: Positive = 20
    # 跨域聚类单个连通分量种子组允许包含的最大源记忆条数。
    dream_cross_domain_max_group_size: Positive = 20
    # 派生与复核时，每条结论至少须引用的不同有效支撑源数量（固定不少于 2 条，自动与手动派生共用）。
    dream_min_sources: Annotated[int, Field(ge=2)] = 2

    # ── 五、目录维护预算 ──────────────────────────────────────────────────────────
    # catalog_update_plan 单批最多归类的新增记忆条数；超限时分片滚动规划。
    catalog_plan_batch_size: Positive = 8
    # 目录归类分批前的无损余弦聚类相似度下限（同簇按批拆送规划器，不丢弃近重复与孤立点）。
    catalog_plan_cluster_sim_threshold: Cosine = 0.50
    # catalog_update_plan 单次发送给模型的 user 消息 UTF-8 字节上限；超限时裁剪为候选主题子集。
    catalog_plan_max_prompt_bytes: Positive = 18000
    # 目录过大触发裁剪时，目录规划通过主题 Dense 索引最多召回的候选主题数。
    catalog_plan_candidate_topics: Positive = 30
    # 是否启用超限二级主题「先压后拆」局部治理（P8.3）。
    catalog_topic_govern_enabled: bool = True
    # 单主题触发局部治理（阶段 1 合并压缩 / 阶段 2 同级二分）的活跃记忆条数门槛（严格大于该值触发）。
    catalog_topic_compact_threshold: Positive = 40
    # 阶段 1 主题内余弦 DBSCAN 提取待合并活跃记忆（含 source 与 derived）子簇的相似度下限。
    catalog_topic_merge_sim: Cosine = 0.80
    # 阶段 1 单批送入 source_memory_merge 的最大活跃记忆条数。
    catalog_topic_merge_batch_size: Annotated[int, Field(ge=2)] = 12
    # 单个领域允许的最大二级主题数；达到上限后禁止阶段 2 继续拆分，保护常驻目录字节预算。
    catalog_domain_max_topics: Positive = 15

    # 源合并保留分和常驻目录渲染。
    # 等价段内活跃度重排权重：strength（访问频次与闲置衰减）与 recency（创建时间衰减）。
    tie_break_weights: dict[Literal["strength", "recency"], float] = Field(
        default_factory=lambda: {"strength": 0.70, "recency": 0.30}
    )
    # 访问强度的时间闲置半衰特征天数（按距最近访问或创建时间的天数做指数衰减）。
    idle_decay_days: Annotated[float, Field(gt=0)] = 180.0
    # 创建时间新鲜度的特征衰减天数（按距创建时间的天数做指数衰减）。
    recency_decay_days: Annotated[float, Field(gt=0)] = 365.0
    # catalog_render 注入到对话上下文的常驻摘要目录 UTF-8 字节上限；设为 0 表示关闭常驻目录文本。
    catalog_max_bytes: NonNegative = 8000

    @model_validator(mode="after")
    def validate_bounds(self):
        """拒绝无法执行的配置组合，例如证据门槛超过组容量，或保留分权重全为零。"""
        if self.tool_result_head_bytes + self.tool_result_tail_bytes > self.tool_result_max_bytes:
            raise ValueError("工具回执首尾字节数超过总预算")
        if self.dream_min_sources > min(self.dream_in_domain_max_group_size, self.dream_cross_domain_max_group_size):
            raise ValueError("派生最少支撑源数超过分组容量")
        if self.dream_in_domain_refine_sim_threshold < self.dream_in_domain_sim_threshold:
            raise ValueError("同域细分阈值须不低于粗聚阈值")
        if self.dream_in_domain_dedup_sim_threshold <= self.dream_in_domain_refine_sim_threshold:
            raise ValueError("同域去重阈值须大于细分阈值")
        if self.dream_in_domain_min_samples > self.dream_in_domain_max_group_size:
            raise ValueError("同域聚类最小样本数超过分组容量")
        weights = self.tie_break_weights
        if set(weights) != {"strength", "recency"} or min(weights.values()) < 0 or max(weights.values()) <= 0:
            raise ValueError("保留分权重必须包含访问强度与新鲜度，且非负、不全为零")
        return self

    @property
    def profile_domain_name(self) -> str:
        """新目录及模型输入采用当前语言对应的固定画像域名。"""
        return PROFILE_DOMAIN_NAMES[self.prompt_language]

    def text(self, zh_text: str, en_text: str) -> str:
        """选择算法生成的固定文案，用户原文和模型生成内容直接保留。"""
        return en_text if self.prompt_language == "en" else zh_text

    def soft_char_limit(self, limit: int) -> int:
        """计算某字段的软截断上限（向上取整，至少为 1）。"""
        return max(1, math.ceil(limit * self.char_limit_soft_multiplier))

    @property
    def max_chars_by_type(self) -> dict[str, int]:
        """为正文写入与 Prompt 校验提供相同的分类型字符上限。"""
        return {
            "user_profile": self.profile_content_max_chars,
            "fact": self.fact_content_max_chars,
            "experience": self.experience_content_max_chars,
        }
