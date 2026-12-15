"""SDK 读取投影、候选和决策模型。平台持久化字段不进入算法契约。"""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from .config import AlgorithmConfig
from .prompt_loader import (
    PromptValidationError,
    _choice,
    _ids,
    _is_empty_optional,
    _object,
    _soft_string,
    _string,
)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("字段不能为空或全空白")
    return value


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("时间必须包含时区")
    return value.astimezone(UTC)


def _unique(values: list[str]) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError("标识符不能重复")
    return values


Text = Annotated[str, AfterValidator(_nonblank)]
Identifiers = Annotated[list[Text], AfterValidator(_unique)]
UTCDateTime = Annotated[datetime, AfterValidator(_utc)]
MemoryType = Literal["user_profile", "fact", "experience"]
Layer = Literal["source", "derived"]
SourceType = Literal["auto_extract", "user_write", "auto_dream"]
DeriveMode = Literal["in_domain", "cross_domain"]


# 算法模型共用严格校验，未知字段会报错，避免某个入口悄悄写出另一种格式。
class CoreModel(BaseModel):
    """严格校验算法内部结构，拒绝字段拼写错误。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


# 事实明细供按需回读，经验的适用条件随正文参加检索。
class MemoryBody(CoreModel):
    """按类型携带明细或适用条件的记忆正文。"""

    content: Text
    details: Text | None = None
    conditions: Text | None = None

    def validate_type(self, memory_type: MemoryType) -> None:
        """构造候选和记录时，检查逐字明细只属于事实、适用条件只属于经验。"""
        if self.details is not None and memory_type != "fact":
            raise ValueError("仅事实允许明细")
        if self.conditions is not None and memory_type != "experience":
            raise ValueError("仅经验允许适用条件")

    def check(self, memory_type: MemoryType, config: AlgorithmConfig) -> None:
        """写入前同时检查字段适用类型和本环境的软上限，超限直接报错。"""
        self.validate_type(memory_type)
        for text, limit in (
            (
                self.content,
                config.soft_char_limit(config.max_chars_by_type[memory_type]),
            ),
            (self.details, config.soft_char_limit(config.fact_details_max_chars)),
            (
                self.conditions,
                config.soft_char_limit(config.experience_conditions_max_chars),
            ),
        ):
            if text is not None and len(text) > limit:
                raise ValueError("记忆字段超过长度限制")

    @property
    def embed_text(self) -> str:
        """给检索和聚类提供正文与适用条件，避免逐字明细干扰语义匹配。"""
        if self.conditions:
            return self.content + "\n" + self.conditions
        return self.content


# 抽取、显式写入和派生先构造候选，交给消解决定是否产生正式版本。
class MemoryCandidate(CoreModel):
    """待消解草稿，不含正式版本号。"""

    layer: Layer
    type: MemoryType
    source_type: SourceType
    user_id: Text
    derive_mode: DeriveMode | None = None
    body: MemoryBody
    source_session_ids: Identifiers = Field(default_factory=list)
    from_refs: Identifiers = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_content(self):
        """检查产生方式与层级相符。派生只能是有源证据的画像或经验。"""
        self.body.validate_type(self.type)
        derived = self.source_type == "auto_dream"
        if derived != (self.layer == "derived"):
            raise ValueError("来源类型与层级不匹配")
        if derived != (self.derive_mode is not None):
            raise ValueError("仅派生记忆须指定派生模式")
        if self.derive_mode == "cross_domain" and self.type != "experience":
            raise ValueError("跨域派生仅支持经验")
        if derived and (self.type == "fact" or not self.from_refs):
            raise ValueError("派生记忆必须是有源支撑的画像或经验")
        if not derived and self.from_refs:
            raise ValueError("新建源候选不能携带前驱引用")
        return self

    @property
    def embed_text(self) -> str:
        """消解时用同一套正文拼法检索候选和已落库条目。"""
        return self.body.embed_text

    def prompt_fields(self) -> dict[str, str]:
        """候选在模型输入中使用保留句柄。"""
        return _prompt_fields("candidate", self.type, self.body)


def _prompt_fields(memory_id: str, kind: MemoryType, body: MemoryBody) -> dict[str, str]:
    """投影出证据正文，排除原文明细和平台元数据。"""
    fields = {"memory_id": memory_id, "type": kind, "content": body.content}
    if body.conditions:
        fields["conditions"] = body.conditions
    return fields


class MemoryItem(CoreModel):
    """已授权的单桶活跃记录投影。不同工具在入口校验各自需要的字段。"""

    model_config = ConfigDict(extra="ignore", from_attributes=True)
    memory_id: Text
    layer: Layer | None = None
    type: MemoryType | None = None
    body: MemoryBody | None = None
    from_refs: Identifiers = Field(default_factory=list)
    derive_mode: DeriveMode | None = None
    created_at: UTCDateTime | None = None
    access_count: int = Field(default=0, ge=0)
    last_accessed_at: UTCDateTime | None = None

    @model_validator(mode="after")
    def validate_fields(self):
        """仅检查传入的字段组合，不要求调用方补齐无关字段。"""
        if self.type and self.body:
            self.body.validate_type(self.type)
        if self.layer == "derived" and self.type == "fact":
            raise ValueError("事实记忆不能是派生层")
        if self.layer == "source" and self.derive_mode:
            raise ValueError("源记忆不能指定派生模式")
        if self.derive_mode == "cross_domain" and self.type not in (None, "experience"):
            raise ValueError("跨域派生仅支持经验")
        return self

    def prompt_fields(self) -> dict[str, str]:
        """构造可替换为局部短句柄的模型输入。"""
        if not self.type or not self.body:
            raise ValueError("构造模型输入需要记忆类型和正文")
        return _prompt_fields(self.memory_id, self.type, self.body)

    @property
    def embed_text(self) -> str:
        """获取供宿主向量化的文本。"""
        if not self.body:
            raise ValueError("生成向量化文本需要正文")
        return self.body.embed_text


class ResolveDecision(CoreModel):
    """消解决策，更新目标必须由本次召回提供。"""

    action: Literal["ADD", "UPDATE", "SKIP"]
    target_memory_id: Text | None = None


class MergedSourceDraft(CoreModel):
    """合并草稿及实际使用的输入标识。"""

    type: MemoryType
    body: MemoryBody
    from_refs: Identifiers = Field(min_length=2)


class MergedDerivedDraft(CoreModel):
    """派生合并后的正文与支撑源。"""

    body: MemoryBody
    from_refs: Identifiers = Field(min_length=2)


class BehaviorDraft(CoreModel):
    """行为模式允许合法空结果。"""

    memory_id: Text
    behavior_pattern: Text | None


class DreamSourceGroup(CoreModel):
    """有序支撑源和允许派生的类型。"""

    derive_mode: DeriveMode
    target_types: list[Literal["user_profile", "experience"]] = Field(min_length=1)
    sources: Identifiers

    @model_validator(mode="after")
    def validate_types(self):
        """跨域只能产生经验，同域允许多种互异的目标类型。"""
        if len(self.target_types) != len(set(self.target_types)):
            raise ValueError("派生目标类型不得重复")
        if self.derive_mode == "cross_domain" and self.target_types != ["experience"]:
            raise ValueError("跨域派生仅支持经验")
        return self


class ReviewPlan(CoreModel):
    """派生复核结论，由宿主复查版本并提交。"""

    action: Literal["RETAIN", "UPDATE", "INVALIDATE"]
    selected_from_refs: Identifiers = Field(default_factory=list)
    replacement_body: MemoryBody | None = None
    reason: Text


class CatalogPlanBatches(CoreModel):
    """分池的有序归类批次。"""

    ordinary_batches: list[Identifiers]
    profile_batches: list[Identifiers]


class TopicSplitAssignment(CoreModel):
    """是否满足同级二分门槛及两组成员。"""

    accepted: bool
    group_a: Identifiers
    group_b: Identifiers


# 共用的 Prompt 记忆字段约定，调用方另行检查本步骤可选的类型、ID 和证据。
TYPES = ("user_profile", "fact", "experience")
DERIVED_TYPES = ("user_profile", "experience")


def _record(row, required, optional=()):
    """检查记录字段及类型，限制事实明细和经验适用条件的使用范围（空字符串或 null 视作未提供）。"""
    _object(row, required, optional)
    for key, item in row.items():
        if key == "type":
            _choice(item, TYPES)
        elif key == "layer":
            _choice(item, ("source", "derived"))
        elif key == "from_refs":
            _ids(item)
        elif key in ("details", "conditions") and _is_empty_optional(item):
            continue
        else:
            _string(item)
    if "conditions" in row and not _is_empty_optional(row["conditions"]) and row["type"] != "experience":
        raise PromptValidationError("仅经验允许适用条件")
    if "details" in row and not _is_empty_optional(row["details"]) and row["type"] != "fact":
        raise PromptValidationError("仅事实允许明细")


def _body(row, types, config):
    """校验成稿类型、正文软上限，以及经验适用条件（空字符串或 null 视作未提供），返回归一化后的字典。"""
    _object(row, ("type", "content"), ("conditions",))
    kind = _choice(row["type"], types)
    normalized = {
        "type": kind,
        "content": _soft_string(
            row["content"],
            config.max_chars_by_type[kind],
            config,
            field_name=f"{kind}.content",
        ),
    }
    if "conditions" in row and not _is_empty_optional(row["conditions"]):
        if kind != "experience":
            raise PromptValidationError("仅经验允许适用条件")
        normalized["conditions"] = _soft_string(
            row["conditions"],
            config.experience_conditions_max_chars,
            config,
            field_name="experience.conditions",
        )
    return normalized
