# -*- coding: utf-8 -*-
"""
Hanzi-ASR: 優化的中文語音識別引擎
基於 FunASR，專為繁體中文優化

特點：
- 繁體中文優化支援
- 速度優化（並行載入、VAD 分段）
- 串流辨識支援
- 標點符號恢復
"""

__version__ = "0.1.0"
__author__ = "SpeakSlow Team"

from .engine import HanziASR, create_engine

__all__ = ["HanziASR", "create_engine", "__version__"]
