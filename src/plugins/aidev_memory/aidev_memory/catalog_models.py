"""两级目录的可序列化工作树、发布快照与工具返回值。"""

from collections.abc import Iterable, Sequence
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import PROFILE_DOMAIN_NAMES
from .models import Identifiers, Text, UTCDateTime
from .prompt_loader import normalize_catalog_name


class _Result(BaseModel):
    """固定发布结果的字段，允许平台输入带有其他元数据。"""

    model_config = ConfigDict(frozen=True, strict=True)


class TopicSpec(_Result):
    """拆分主题的语义原型。"""

    name: Text
    summary: Text

    @property
    def embed_text(self) -> str:
        """供平台计算原型向量的文本。"""
        return f"{self.name}\n{self.summary}".strip()


class TopicSplitDecision(_Result):
    """仅在决定拆分时返回两个原型。"""

    split: bool
    topic_a: TopicSpec | None = None
    topic_b: TopicSpec | None = None

    @model_validator(mode="after")
    def validate_specs(self) -> Self:
        """确保两个原型同时存在或同时缺省。"""
        if self.split != (self.topic_a is not None) or self.split != (self.topic_b is not None):
            raise ValueError("拆分时必须提供两个主题，不拆分时不能提供主题")
        return self


class CatalogDomain(_Result):
    """发布快照中的一级领域。"""

    domain_id: Text
    name: Text
    summary: Text
    topic_ids: Identifiers = Field(min_length=1)
    is_profile: bool = False


class CatalogTopic(TopicSpec):
    """发布快照中的二级主题。"""

    topic_id: Text
    domain_id: Text
    memory_ids: Identifiers = Field(min_length=1)
    is_profile: bool = False


class CatalogSnapshot(_Result):
    """单桶完整快照，主题成员和待归类成员互斥。"""

    snapshot_id: Text
    user_id: Text
    domains: list[CatalogDomain]
    topics: list[CatalogTopic]
    unassigned_ids: Identifiers = Field(default_factory=list)
    created_at: UTCDateTime

    @model_validator(mode="after")
    def validate_tree(self) -> Self:
        """核对领域与主题双向引用、画像域唯一性和全局成员唯一性。"""
        topics = {topic.topic_id: topic for topic in self.topics}
        if len(topics) != len(self.topics) or len({d.domain_id for d in self.domains}) != len(self.domains):
            raise ValueError("同层目录节点的标识不能重复")
        profiles = [domain for domain in self.domains if domain.is_profile]
        if len(profiles) > 1 or any(domain.name not in PROFILE_DOMAIN_NAMES.values() for domain in profiles):
            raise ValueError("画像领域必须唯一且使用固定名称")
        for domain in self.domains:
            for topic_id in domain.topic_ids:
                topic = topics.pop(topic_id, None)
                if topic is None or topic.domain_id != domain.domain_id or topic.is_profile != domain.is_profile:
                    raise ValueError("主题归属与领域不一致或被重复引用")
        if topics:
            raise ValueError("存在未归入领域的主题")
        members = [*self.unassigned_ids, *(mid for topic in self.topics for mid in topic.memory_ids)]
        if len(members) != len(set(members)):
            raise ValueError("记忆在目录中重复出现")
        return self


class CatalogWorkDomain(BaseModel):
    """规划期间允许暂时没有主题或摘要的领域。"""

    domain_id: Text
    name: Text
    is_profile: bool = False
    topic_ids: Identifiers = Field(default_factory=list)
    summary: Text | None = None
    refresh: bool = False


class CatalogWorkTopic(BaseModel):
    """规划期间的主题，成员替换后可直接读取最新规模。"""

    topic_id: Text
    domain_id: Text
    name: Text
    is_profile: bool = False
    memory_ids: Identifiers = Field(default_factory=list)
    summary: Text | None = None
    refresh: bool = False

    @property
    def size(self) -> int:
        """返回当前成员数。"""
        return len(self.memory_ids)

    @property
    def allowed_merge_types(self) -> tuple[str, ...]:
        """限定压缩合并时允许产出的记忆类型。"""
        return ("user_profile",) if self.is_profile else ("fact", "experience")


class CatalogWorkTree(BaseModel):
    """单次整理的可变工作树，空节点在最终生成快照前仍可复用。"""

    baseline_snapshot_id: Text | None = None
    domains: dict[str, CatalogWorkDomain] = Field(default_factory=dict)
    topics: dict[str, CatalogWorkTopic] = Field(default_factory=dict)
    new_topic_ids: set[Text] = Field(default_factory=set)
    grown_topic_ids: set[Text] = Field(default_factory=set)

    @classmethod
    def from_snapshot(cls, snapshot: CatalogSnapshot | None, *, removed_ids: Iterable[str] = ()) -> Self:
        """复制基线并剔除失效成员；上轮未归类成员由平台重试。"""
        if snapshot is None:
            return cls()
        tree = cls(
            baseline_snapshot_id=snapshot.snapshot_id,
            domains={d.domain_id: CatalogWorkDomain(**d.model_dump()) for d in snapshot.domains},
            topics={t.topic_id: CatalogWorkTopic(**t.model_dump()) for t in snapshot.topics},
        )
        tree.remove_members(removed_ids)
        return tree

    def remove_members(self, removed: Iterable[str]) -> None:
        """移除失效成员并标记需要刷新摘要的主题。"""
        removed_ids = set(removed)
        if not removed_ids:
            return
        for topic in self.topics.values():
            if not removed_ids.isdisjoint(topic.memory_ids):
                topic.memory_ids = [mid for mid in topic.memory_ids if mid not in removed_ids]
                topic.refresh = True

    def oversized_topics(
        self, threshold: int, mode: Literal["incremental", "rebuild"] = "incremental"
    ) -> list[CatalogWorkTopic]:
        """固定本轮治理范围，增量模式仅检查本轮有新成员落位的主题。"""
        if mode not in ("incremental", "rebuild"):
            raise ValueError("目录整理模式必须是 incremental 或 rebuild")
        return [
            topic
            for topic in self.topics.values()
            if topic.size > threshold and (mode == "rebuild" or topic.topic_id in self.grown_topic_ids)
        ]

    def replace_topic_members(self, topic_id: str, *, removed: Iterable[str], added: Iterable[str]) -> None:
        """用平台提交合并后的新记忆替换旧成员，保留未参与合并的记忆顺序。"""
        topic = self.topics[topic_id]
        removed_ids = set(removed)
        kept = [mid for mid in topic.memory_ids if mid not in removed_ids]
        members = list(dict.fromkeys([*kept, *added]))
        if members != topic.memory_ids:
            topic.memory_ids = members
            topic.refresh = True

    def can_split(self, topic: CatalogWorkTopic, max_topics: int) -> bool:
        """同级二分后领域主题数不能超过上限。"""
        return len(self.domains[topic.domain_id].topic_ids) < max_topics

    def sibling_names(self, topic: CatalogWorkTopic) -> list[str]:
        """按领域内顺序返回同级其他主题名。"""
        return [self.topics[tid].name for tid in self.domains[topic.domain_id].topic_ids if tid != topic.topic_id]

    def apply_topic_split(
        self,
        topic_id: str,
        topic_a: TopicSpec,
        group_a: Sequence[str],
        topic_b: TopicSpec,
        group_b: Sequence[str],
    ) -> None:
        """将已通过分组门槛的两个主题放入原位置，保留原型摘要并刷新父域。"""
        topic = self.topics[topic_id]
        domain = self.domains[topic.domain_id]
        members = [*group_a, *group_b]
        if not group_a or not group_b or len(members) != len(set(members)) or set(members) != set(topic.memory_ids):
            raise ValueError("拆分后的两组必须非空且无重无漏覆盖原主题")
        names = {normalize_catalog_name(name) for name in self.sibling_names(topic)}
        for spec in (topic_a, topic_b):
            key = normalize_catalog_name(spec.name)
            if key in names:
                raise ValueError("拆分主题与同级主题重名")
            names.add(key)
        position = domain.topic_ids.index(topic_id)
        children = [
            CatalogWorkTopic(
                topic_id=uuid4().hex,
                domain_id=domain.domain_id,
                is_profile=domain.is_profile,
                name=spec.name,
                summary=spec.summary,
                memory_ids=list(group),
            )
            for spec, group in ((topic_a, group_a), (topic_b, group_b))
        ]
        domain.topic_ids[position : position + 1] = [child.topic_id for child in children]
        domain.refresh = True
        del self.topics[topic_id]
        self.new_topic_ids.discard(topic_id)
        self.grown_topic_ids.discard(topic_id)
        for child in children:
            self.topics[child.topic_id] = child
            self.new_topic_ids.add(child.topic_id)

    def prune(self) -> None:
        """所有批次结束后统一删除空主题、空领域。"""
        for tid, topic in list(self.topics.items()):
            if not topic.memory_ids:
                domain = self.domains[topic.domain_id]
                domain.topic_ids.remove(tid)
                domain.refresh = True
                del self.topics[tid]
                self.new_topic_ids.discard(tid)
                self.grown_topic_ids.discard(tid)
        self.domains = {did: domain for did, domain in self.domains.items() if domain.topic_ids}


class CatalogPlanStepResult(_Result):
    """单批归类后的工作树和本批未归类记忆。"""

    tree: CatalogWorkTree
    unassigned_ids: Identifiers


class CatalogSnapshotResult(_Result):
    """快照内容未变时返回原基线。"""

    snapshot: CatalogSnapshot
    changed: bool
