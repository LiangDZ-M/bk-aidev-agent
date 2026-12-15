"""按 UTF-8 字节计量文本与工具回包。JSON 预算包含字段名、转义及元数据。"""

import json


def utf8_bytes(text: str) -> int:
    """计算字符串按 UTF-8 编码后的字节长度，供目录渲染、浏览、精读和 Prompt 预算校验共用。"""
    return len(text.encode("utf-8"))


def json_bytes(value) -> int:
    """计算任意 JSON 可序列化对象经 json.dumps(ensure_ascii=False) 后的 UTF-8 字节数。"""
    return utf8_bytes(json.dumps(value, ensure_ascii=False))


def result_budget(requested: int | None, configured: int) -> int:
    """解析工具回包字节预算：调用方传入的 requested 只能比配置上限 configured 更小或相等。"""
    if requested is not None and (type(requested) is not int or requested <= 0):
        raise ValueError("max_bytes 必须为正整数")
    return min(requested or configured, configured)


def truncate_utf8(text: str, max_bytes: int, suffix: str = "") -> str:
    """保留完整字符并为截断标记预留空间。仅标记就超限时返回其可容纳的前缀。"""
    if max_bytes < 0:
        raise ValueError("max_bytes 不能为负数")
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    available = max_bytes - utf8_bytes(suffix)
    if available < 0:
        return suffix.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    return encoded[:available].decode("utf-8", errors="ignore") + suffix
