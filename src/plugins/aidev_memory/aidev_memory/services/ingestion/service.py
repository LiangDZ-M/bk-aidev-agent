"""MemoryIngestionService：显式写入规范化与记忆消解服务。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from functools import partial

from .merger import merge_derived_items, merge_source_items
from .prompts import EXTRACT_WRITE_MEMORIES_PROMPTS
from .resolver import decide_resolution, filter_recalled_matches
from ...enums import DeriveMode, MemoryLayer, MemoryType, PromptName, ResolveAction
from ...exceptions import InvalidInputError, InvalidOptionsError
from ...packages.fallbacks import apply_soft_char_limit
from ...packages.prompting import TYPES, invoke_prompt, rows_to_source_drafts, validate_extracted_memories
from ...packages.text_utils import join_details
from ...protocols._validation import check_enum, check_nonblank_str, check_optional_str, check_utc_datetime
from ...protocols.config import AlgorithmConfig
from ...protocols.ingestion import DerivedSourceBundle, ResolveResult
from ...protocols.llm import EmbedInvoker, LLMInvoker, RuntimeHooks
from ...protocols.memory import MemoryDraft, MemoryInput


def _normalize_write_date(write_date: str | None) -> str | None:
    if write_date is None:
        return datetime.now(UTC).date().isoformat()
    if write_date == "":
        return None
    if type(write_date) is not str:
        raise InvalidInputError("write_date 必须为 YYYY-MM-DD 字符串或 None")
    try:
        if date.fromisoformat(write_date).isoformat() != write_date:
            raise ValueError(write_date)
    except ValueError as exc:
        raise InvalidInputError("write_date 必须为 YYYY-MM-DD 格式") from exc
    return write_date


class MemoryIngestionService:
    """记忆显式写入规范化、工具描述写作规范渲染与记忆消解无状态服务（脱敏由宿主后台统一负责）。"""

    def __init__(self, config: AlgorithmConfig | None = None) -> None:
        if config is not None and not isinstance(config, AlgorithmConfig):
            raise InvalidOptionsError("config 必须为 AlgorithmConfig 或 None")
        self._config = config or AlgorithmConfig()

    @property
    def config(self) -> AlgorithmConfig:
        return self._config

    def memory_write_guide(
        self,
        *,
        memory_types: Sequence[MemoryType | str] | None = None,
    ) -> str:
        """渲染可注入平台写入/更新工具 description 的记忆类型描述与记忆形成要求（纯计算，不调 LLM）。"""
        if memory_types is None:
            selected_types: tuple[MemoryType, ...] = (
                MemoryType.USER_PROFILE,
                MemoryType.FACT,
                MemoryType.EXPERIENCE,
            )
        else:
            if isinstance(memory_types, (str, bytes)) or not isinstance(memory_types, Iterable):
                raise InvalidInputError("memory_types 必须为 MemoryType 序列或 None")
            parsed: list[MemoryType] = []
            for raw_type in memory_types:
                mem_type = check_enum(raw_type, MemoryType, "memory_types")
                assert mem_type is not None
                if mem_type not in parsed:
                    parsed.append(mem_type)
            if not parsed:
                raise InvalidInputError("memory_types 不能为空")
            selected_types = tuple(parsed)

        cfg = self._config
        if cfg.prompt_language.value == "en":
            type_lines = {
                MemoryType.USER_PROFILE: (
                    f"- user_profile: Lasting attributes, preferences, or habits of the current user "
                    f"(exclude one-off task requests and other people). content <= {cfg.profile_content_max_chars} chars "
                    f'in third person (e.g. "The user ..."); omit details and conditions.'
                ),
                MemoryType.FACT: (
                    f"- fact: Concrete events, objective facts, decisions, task status/outcomes, or info about others "
                    f"(do not state unexecuted plans or guesses as verified facts). content <= {cfg.fact_content_max_chars} chars "
                    f"in third person; fill details (<= {cfg.fact_details_max_chars} chars) in structured form "
                    f"(tables, code, configs, command outputs, multi-line plans) only when needed beyond content, "
                    f"otherwise omit; omit conditions."
                ),
                MemoryType.EXPERIENCE: (
                    f"- experience: Reusable methods, standards, user corrections, or pitfalls with clear triggers and outcomes. "
                    f"content <= {cfg.experience_content_max_chars} chars organized with Scenario / Approach "
                    f"(optional Verification / Caution); fill conditions (<= {cfg.experience_conditions_max_chars} chars) "
                    f"only for shared prerequisites across the whole method, otherwise omit; omit details."
                ),
            }
            sections = [
                "Memory Types & Field Rules:",
                *(type_lines[item] for item in selected_types),
                "Extraction & Writing Requirements:",
                "- Keep each memory standalone on one independently queryable claim; replace vague pronouns with explicit subjects (e.g. 'the user' or concrete names).",
                "- Stay faithful to evidence: preserve proper nouns, exact numbers, units, and explicit dates; do not invent details or do mental arithmetic totals.",
                "- For explicit writes without specifying memory_type, pass raw text in content for automatic classification and splitting; when specifying memory_type or updating an existing memory, follow the type boundaries, formats, and character limits above.",
            ]
            return "\n".join(sections)

        type_lines_zh = {
            MemoryType.USER_PROFILE: (
                f"- user_profile（用户画像）：记录当前用户本人稳定的身份属性及长期偏好/习惯"
                f"（不含单次临时要求与他人信息）；content ≤ {cfg.profile_content_max_chars} 字符，"
                f"使用第三人称陈述（如「用户的〈属性〉是〈值〉」「用户在〈场景〉时〈偏好/习惯〉」）；不填 details 和 conditions。"
            ),
            MemoryType.FACT: (
                f"- fact（事实）：记录具体发生或已确立的客观事实、决策约束、任务进展/结果及他人信息"
                f"（不得将未执行计划或猜测写成已验证事实）；content ≤ {cfg.fact_content_max_chars} 字符，"
                f"第三人称写明主旨与关键时间/数值；仅当正文写不全且需原样留存表格、代码、配置、命令输出或多行计划时"
                f"结构化填写 details（≤ {cfg.fact_details_max_chars} 字符），否则省略；不填 conditions。"
            ),
            MemoryType.EXPERIENCE: (
                f"- experience（经验）：记录同类情境下可复用的方法、操作规范、修正要求或有明确触发条件与后果的避坑教训；"
                f"content ≤ {cfg.experience_content_max_chars} 字符，按「场景：」「做法：」（选填「验证：」「注意：」）组织；"
                f"仅在整套方法依赖共同前提（环境/版本/范围）时填写 conditions（≤ {cfg.experience_conditions_max_chars} 字符），否则省略；不填 details。"
            ),
        }
        sections_zh = [
            "记忆类型与字段规范：",
            *(type_lines_zh[item] for item in selected_types),
            "记忆抽取与写入要求：",
            "- 独立自包含：每条记忆聚焦单一可独立检索或更新的命题，用明确主体（“用户”或具体人名/系统名）替换“它/这个/刚才”等含混指代。",
            "- 忠实证据与时间：保留原始专名、精确数值、单位与明确日期，不编造未提及细节，不对多笔原始数值自行心算汇总。",
            "- 写入与更新口径：写入时若未指定 memory_type，可直接传纯文本 content 由后端自动分类拆分；显式指定 memory_type 或更新已有记忆时，严格遵守上述类型边界、正文格式与字符上限。",
        ]
        return "\n".join(sections_zh)

    def prepare_write(
        self,
        content: str,
        *,
        memory_type: MemoryType | str | None = None,
        details: str | None = None,
        conditions: str | None = None,
        write_date: str | None = None,
        llm: LLMInvoker | None = None,
        hooks: RuntimeHooks | None = None,
    ) -> tuple[MemoryDraft, ...]:
        """显式写入准备：指定 memory_type 时走纯结构校验（返回 1 条）；未指定时走 extract_write_memories 抽取 1..N 条草稿。"""
        if hooks is not None and not isinstance(hooks, RuntimeHooks):
            raise InvalidOptionsError("hooks 必须为 RuntimeHooks 或 None")
        raw_content = check_nonblank_str(content, "content")
        mtype = check_enum(memory_type, MemoryType, "memory_type", allow_none=True, blank_to_none=True)
        clean_details = check_optional_str(details, "details", blank_to_none=True)
        clean_cond = check_optional_str(conditions, "conditions", blank_to_none=True)

        if mtype is not None:
            if clean_details is not None and mtype != MemoryType.FACT:
                raise InvalidInputError("仅 fact 类型记忆允许携带 details")
            if clean_cond is not None and mtype != MemoryType.EXPERIENCE:
                raise InvalidInputError("仅 experience 类型记忆允许携带 conditions")

            sanitized_content = apply_soft_char_limit(
                raw_content,
                self._config.max_chars_by_type[mtype.value],
                self._config,
                error_cls=InvalidInputError,
            )
            sanitized_cond: str | None = None
            if clean_cond is not None:
                sanitized_cond = apply_soft_char_limit(
                    clean_cond,
                    self._config.experience_conditions_max_chars,
                    self._config,
                    error_cls=InvalidInputError,
                )
            sanitized_details = (
                join_details([clean_details], self._config, deduplicate=False) if clean_details is not None else None
            )

            draft = MemoryDraft(
                layer=MemoryLayer.SOURCE,
                memory_type=mtype,
                content=sanitized_content,
                details=sanitized_details,
                conditions=sanitized_cond,
            )
            draft.check_limits(self._config)
            return (draft,)

        if clean_details is not None or clean_cond is not None:
            raise InvalidInputError("未指定 memory_type 时不能传入 details 或 conditions")
        if not callable(llm):
            raise InvalidInputError("未指定 memory_type 时必须提供可调用的模型回调 llm")

        effective_date = _normalize_write_date(write_date)
        rows = invoke_prompt(
            llm,
            PromptName.EXTRACT_WRITE_MEMORIES,
            EXTRACT_WRITE_MEMORIES_PROMPTS,
            {"write_date": effective_date, "content": raw_content},
            self._config,
            content_types=TYPES,
            validator=partial(
                validate_extracted_memories,
                suppress_details=False,
                config=self._config,
                min_items=1,
            ),
            hooks=hooks,
        )
        return rows_to_source_drafts(rows, config=self._config)

    def resolve(
        self,
        candidate: MemoryDraft,
        recalled_matches: Sequence[MemoryInput],
        *,
        llm: LLMInvoker,
        candidate_vector: Sequence[float] | None = None,
        match_vectors: Mapping[str, Sequence[float]] | None = None,
        embed: EmbedInvoker | None = None,
        load_derived_sources: Callable[[str], DerivedSourceBundle] | None = None,
        now: datetime | None = None,
        hooks: RuntimeHooks | None = None,
    ) -> ResolveResult:
        """记忆消解：完成相似度过滤与 ADD/UPDATE/SKIP 判定，并在 UPDATE 分支内自动执行源/派生合并子流程。"""
        if not isinstance(candidate, MemoryDraft):
            raise InvalidInputError("candidate 必须为 MemoryDraft")
        if not callable(llm):
            raise InvalidInputError("需要提供可调用的单次同步模型回调 llm")
        if hooks is not None and not isinstance(hooks, RuntimeHooks):
            raise InvalidOptionsError("hooks 必须为 RuntimeHooks 或 None")
        if candidate.layer == MemoryLayer.SOURCE and candidate.from_refs:
            raise InvalidInputError("新写入或抽取的 source 候选不能预先携带 from_refs")
        candidate.check_limits(self._config)
        checked_now = check_utc_datetime(now, "now", allow_none=True)

        selected_matches, exact_skip_id = filter_recalled_matches(
            candidate,
            recalled_matches,
            self._config,
            candidate_vector=candidate_vector,
            match_vectors=match_vectors,
            embed=embed,
        )
        if exact_skip_id is not None:
            return ResolveResult(
                action=ResolveAction.SKIP,
                target_memory_id=exact_skip_id,
            )
        if not selected_matches:
            return ResolveResult(
                action=ResolveAction.ADD,
                final_draft=candidate,
            )

        action, target_id, update_mode = decide_resolution(
            candidate,
            selected_matches,
            llm,
            self._config,
            hooks=hooks,
        )
        if action == ResolveAction.SKIP:
            return ResolveResult(
                action=ResolveAction.SKIP,
                target_memory_id=target_id,
            )
        if action == ResolveAction.ADD:
            return ResolveResult(
                action=ResolveAction.ADD,
                final_draft=candidate,
            )

        assert target_id is not None
        target_rec = next(item for item in selected_matches if item.memory_id == target_id)
        normalized_target = MemoryInput(
            memory_id=target_rec.memory_id,
            layer=target_rec.layer or candidate.layer,
            memory_type=target_rec.memory_type or candidate.memory_type,
            content=target_rec.content,
            details=target_rec.details,
            conditions=target_rec.conditions,
            derive_mode=target_rec.derive_mode,
            from_refs=target_rec.from_refs,
            created_at=target_rec.created_at,
            citation_count=target_rec.citation_count,
            last_cited_at=target_rec.last_cited_at,
        )

        if candidate.layer == MemoryLayer.DERIVED:
            if load_derived_sources is None or not callable(load_derived_sources):
                raise InvalidInputError("derived 层 UPDATE 合并必须提供可调用的 load_derived_sources 回调")
            bundle = load_derived_sources(target_id)
            if not isinstance(bundle, DerivedSourceBundle):
                raise InvalidInputError("load_derived_sources 必须返回 DerivedSourceBundle")
            effective_mode = (
                candidate.derive_mode or normalized_target.derive_mode or bundle.derive_mode or DeriveMode.IN_DOMAIN
            )
            default_min = max(1, min(self._config.dream_min_sources, len({src.memory_id for src in bundle.sources})))
            final_derived = merge_derived_items(
                candidate.memory_type,
                effective_mode,
                [(normalized_target.memory_id, normalized_target), ("candidate", candidate)],
                bundle,
                llm,
                self._config,
                default_min_sources=default_min,
                fallback_refs=candidate.from_refs,
                now=checked_now,
                hooks=hooks,
            )
            return ResolveResult(
                action=ResolveAction.UPDATE,
                target_memory_id=target_id,
                update_mode=None,
                final_draft=final_derived,
            )

        assert update_mode is not None
        (merged_source,) = merge_source_items(
            [(normalized_target.memory_id, normalized_target), ("candidate", candidate)],
            llm,
            self._config,
            target_type=candidate.memory_type,
            update_mode=update_mode,
            now=checked_now,
            hooks=hooks,
        )
        final_source = MemoryDraft(
            layer=MemoryLayer.SOURCE,
            memory_type=merged_source.memory_type,
            content=merged_source.content,
            details=merged_source.details,
            conditions=merged_source.conditions,
            from_refs=(target_id,),
        )
        return ResolveResult(
            action=ResolveAction.UPDATE,
            target_memory_id=target_id,
            update_mode=update_mode,
            final_draft=final_source,
        )
