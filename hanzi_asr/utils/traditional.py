# -*- coding: utf-8 -*-
"""
簡繁體中文轉換工具
"""

try:
    import opencc
    _converter_s2t = opencc.OpenCC('s2t')  # 簡體到繁體
    _converter_t2s = opencc.OpenCC('t2s')  # 繁體到簡體
    _HAS_OPENCC = True
except ImportError:
    _HAS_OPENCC = False


def to_traditional(text: str) -> str:
    """
    將簡體中文轉換為繁體中文

    Args:
        text: 簡體中文文字

    Returns:
        繁體中文文字

    注意:
        需要安裝 opencc-python-reimplemented：
        pip install opencc-python-reimplemented
    """
    if not _HAS_OPENCC:
        raise ImportError(
            "簡繁轉換需要 opencc，請執行: pip install opencc-python-reimplemented"
        )
    return _converter_s2t.convert(text)


def to_simplified(text: str) -> str:
    """
    將繁體中文轉換為簡體中文

    Args:
        text: 繁體中文文字

    Returns:
        簡體中文文字
    """
    if not _HAS_OPENCC:
        raise ImportError(
            "簡繁轉換需要 opencc，請執行: pip install opencc-python-reimplemented"
        )
    return _converter_t2s.convert(text)
