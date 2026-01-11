# -*- coding: utf-8 -*-
"""
Hanzi-ASR 核心引擎
基於 FunASR 的優化版本，專為中文（含繁體）設計
"""

import os
import logging
import threading
import time
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


class HanziASR:
    """
    Hanzi-ASR 主引擎類

    特點：
    - 並行模型載入，加速初始化
    - VAD 語音活動檢測優化
    - 串流辨識支援
    - 簡繁體自動轉換

    使用範例：
        >>> from hanzi_asr import HanziASR
        >>> asr = HanziASR()
        >>> asr.initialize()
        >>> result = asr.transcribe("audio.wav")
        >>> print(result["text"])
    """

    def __init__(
        self,
        device: str = "cpu",
        ncpu: int = None,
        use_vad: bool = True,
        use_punc: bool = True,
        convert_traditional: bool = False,
        model_revision: str = "v2.0.4",
    ):
        """
        初始化 Hanzi-ASR 引擎

        Args:
            device: 運算設備 ("cpu" 或 "cuda")
            ncpu: CPU 線程數，預設自動偵測
            use_vad: 是否啟用 VAD 語音活動檢測
            use_punc: 是否啟用標點恢復
            convert_traditional: 是否轉換為繁體中文
            model_revision: FunASR 模型版本
        """
        self.device = device
        self.ncpu = ncpu or min(os.cpu_count() or 4, 8)
        self.use_vad = use_vad
        self.use_punc = use_punc
        self.convert_traditional = convert_traditional
        self.model_revision = model_revision

        # 模型實例
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.streaming_model = None

        # 狀態
        self.initialized = False
        self.transcription_count = 0
        self.total_audio_duration = 0.0

        # 串流狀態
        self._streaming_cache = {}
        self._streaming_text = ""

    def initialize(self, parallel: bool = True) -> Dict[str, Any]:
        """
        初始化所有模型

        Args:
            parallel: 是否並行載入模型（加速初始化）

        Returns:
            初始化結果字典
        """
        if self.initialized:
            return {"success": True, "message": "模型已初始化"}

        try:
            start_time = time.time()
            logger.info("正在初始化 Hanzi-ASR 模型...")

            if parallel:
                results = self._parallel_load_models()
            else:
                results = self._sequential_load_models()

            # 檢查結果
            failed = [name for name, success in results.items() if not success]
            if failed:
                return {
                    "success": False,
                    "error": f"模型載入失敗: {', '.join(failed)}",
                }

            elapsed = time.time() - start_time
            self.initialized = True
            logger.info(f"Hanzi-ASR 初始化完成，耗時: {elapsed:.2f} 秒")

            return {
                "success": True,
                "message": f"初始化成功，耗時: {elapsed:.2f} 秒",
                "load_time": elapsed,
            }

        except ImportError:
            return {
                "success": False,
                "error": "FunASR 未安裝，請執行: pip install funasr",
            }
        except Exception as e:
            logger.error(f"初始化失敗: {e}")
            return {"success": False, "error": str(e)}

    def _parallel_load_models(self) -> Dict[str, bool]:
        """並行載入模型"""
        results = {}

        def load_model(name: str, load_func):
            thread_start = time.time()
            results[name] = load_func()
            logger.info(f"{name} 模型載入耗時: {time.time() - thread_start:.2f} 秒")

        threads = [
            threading.Thread(target=load_model, args=("asr", self._load_asr_model)),
        ]

        if self.use_vad:
            threads.append(
                threading.Thread(target=load_model, args=("vad", self._load_vad_model))
            )

        if self.use_punc:
            threads.append(
                threading.Thread(target=load_model, args=("punc", self._load_punc_model))
            )

        for t in threads:
            t.start()

        for t in threads:
            t.join(timeout=300)

        return results

    def _sequential_load_models(self) -> Dict[str, bool]:
        """順序載入模型"""
        results = {"asr": self._load_asr_model()}

        if self.use_vad:
            results["vad"] = self._load_vad_model()

        if self.use_punc:
            results["punc"] = self._load_punc_model()

        return results

    def _load_asr_model(self) -> bool:
        """載入 ASR 模型"""
        try:
            from funasr import AutoModel

            self.asr_model = AutoModel(
                model="damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                model_revision=self.model_revision,
                disable_update=True,
                device=self.device,
                ncpu=self.ncpu,
                quantize=True,  # ONNX 量化加速
            )
            logger.info(f"ASR 模型載入完成 (ncpu={self.ncpu})")
            return True
        except Exception as e:
            logger.error(f"ASR 模型載入失敗: {e}")
            return False

    def _load_vad_model(self) -> bool:
        """載入 VAD 模型"""
        try:
            from funasr import AutoModel

            self.vad_model = AutoModel(
                model="damo/speech_fsmn_vad_zh-cn-16k-common-pytorch",
                model_revision=self.model_revision,
                disable_update=True,
                device=self.device,
                max_single_segment_time=30000,  # 最大單段 30 秒
            )
            logger.info("VAD 模型載入完成")
            return True
        except Exception as e:
            logger.error(f"VAD 模型載入失敗: {e}")
            return False

    def _load_punc_model(self) -> bool:
        """載入標點恢復模型"""
        try:
            from funasr import AutoModel

            self.punc_model = AutoModel(
                model="damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
                model_revision=self.model_revision,
                disable_update=True,
                device=self.device,
            )
            logger.info("標點恢復模型載入完成")
            return True
        except Exception as e:
            logger.error(f"標點恢復模型載入失敗: {e}")
            return False

    def transcribe(
        self,
        audio_path: str,
        batch_size_s: int = 30,
        hotword: str = "",
    ) -> Dict[str, Any]:
        """
        轉錄音頻文件

        Args:
            audio_path: 音頻文件路徑
            batch_size_s: 批次處理秒數
            hotword: 熱詞（提高特定詞彙識別率）

        Returns:
            轉錄結果字典，包含 text, raw_text, confidence, duration 等
        """
        if not self.initialized:
            init_result = self.initialize()
            if not init_result["success"]:
                return init_result

        if not os.path.exists(audio_path):
            return {"success": False, "error": f"音頻文件不存在: {audio_path}"}

        try:
            start_time = time.time()

            # VAD 檢測
            vad_segments = None
            if self.use_vad and self.vad_model:
                vad_segments = self._run_vad(audio_path, batch_size_s)

            # ASR 識別
            asr_result = self.asr_model.generate(
                input=audio_path,
                batch_size_s=batch_size_s,
                hotword=hotword,
                cache={},
            )

            # 提取文字
            raw_text = self._extract_text(asr_result)

            # 標點恢復
            final_text = raw_text
            if self.use_punc and self.punc_model and raw_text.strip():
                final_text = self._add_punctuation(raw_text)

            # 簡繁轉換
            if self.convert_traditional:
                final_text = self._to_traditional(final_text)
                raw_text = self._to_traditional(raw_text)

            elapsed = time.time() - start_time
            duration = self._get_audio_duration(audio_path)

            self.transcription_count += 1
            self.total_audio_duration += duration

            return {
                "success": True,
                "text": final_text,
                "raw_text": raw_text,
                "confidence": self._extract_confidence(asr_result),
                "duration": duration,
                "process_time": elapsed,
                "rtf": elapsed / duration if duration > 0 else 0,
                "language": "zh-TW" if self.convert_traditional else "zh-CN",
                "vad_segments": vad_segments,
            }

        except Exception as e:
            logger.error(f"轉錄失敗: {e}")
            return {"success": False, "error": str(e)}

    def _run_vad(self, audio_path: str, batch_size_s: int) -> Optional[List]:
        """執行 VAD 檢測"""
        try:
            result = self.vad_model.generate(input=audio_path, batch_size_s=batch_size_s)
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], list):
                    return result[0] if isinstance(result[0][0], list) else result
                elif isinstance(result[0], dict) and "value" in result[0]:
                    return result[0]["value"]
            return None
        except Exception as e:
            logger.warning(f"VAD 檢測失敗: {e}")
            return None

    def _extract_text(self, result) -> str:
        """從 ASR 結果提取文字"""
        if isinstance(result, list) and len(result) > 0:
            if isinstance(result[0], dict) and "text" in result[0]:
                return result[0]["text"]
            return str(result[0])
        return str(result)

    def _extract_confidence(self, result) -> float:
        """從 ASR 結果提取置信度"""
        if isinstance(result, list) and len(result) > 0:
            return getattr(result[0], "confidence", 0.0)
        return 0.0

    def _add_punctuation(self, text: str) -> str:
        """添加標點符號"""
        try:
            result = self.punc_model.generate(input=text)
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict) and "text" in result[0]:
                    return result[0]["text"]
                return str(result[0])
            return text
        except Exception as e:
            logger.warning(f"標點恢復失敗: {e}")
            return text

    def _to_traditional(self, text: str) -> str:
        """簡體轉繁體"""
        try:
            from .utils.traditional import to_traditional
            return to_traditional(text)
        except ImportError:
            logger.warning("簡繁轉換模組未安裝")
            return text

    def _get_audio_duration(self, audio_path: str) -> float:
        """獲取音頻時長"""
        try:
            import librosa
            return librosa.get_duration(filename=audio_path)
        except:
            return 0.0

    # ==================== 串流辨識 API ====================

    def streaming_start(self) -> Dict[str, Any]:
        """開始串流辨識"""
        if not self.streaming_model:
            if not self._load_streaming_model():
                return {"success": False, "error": "串流模型載入失敗"}

        self._streaming_cache = {}
        self._streaming_text = ""
        return {"success": True, "message": "串流辨識已開始"}

    def streaming_feed(self, audio_chunk, is_final: bool = False) -> Dict[str, Any]:
        """餵入音頻數據"""
        if not self.streaming_model:
            return {"success": False, "error": "串流模型未初始化"}

        try:
            import numpy as np

            if isinstance(audio_chunk, bytes):
                audio_chunk = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0

            result = self.streaming_model.generate(
                input=audio_chunk,
                cache=self._streaming_cache,
                is_final=is_final,
                chunk_size=[0, 5, 2],  # 超極速模式
                encoder_chunk_look_back=1,
                decoder_chunk_look_back=0,
            )

            current_text = self._extract_text(result)
            if current_text:
                self._streaming_text = current_text

            return {
                "success": True,
                "partial_text": self._streaming_text,
                "is_final": is_final,
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    def streaming_end(self) -> Dict[str, Any]:
        """結束串流辨識"""
        final_text = self._streaming_text

        if self.use_punc and self.punc_model and final_text.strip():
            final_text = self._add_punctuation(final_text)

        if self.convert_traditional:
            final_text = self._to_traditional(final_text)

        self._streaming_cache = {}
        self._streaming_text = ""

        return {"success": True, "text": final_text}

    def _load_streaming_model(self) -> bool:
        """載入串流模型"""
        try:
            from funasr import AutoModel

            self.streaming_model = AutoModel(
                model="paraformer-zh-streaming",
                model_revision=self.model_revision,
                disable_update=True,
                device=self.device,
                ncpu=self.ncpu,
                quantize=True,
            )
            logger.info("串流模型載入完成")
            return True
        except Exception as e:
            logger.error(f"串流模型載入失敗: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """獲取統計信息"""
        return {
            "transcription_count": self.transcription_count,
            "total_audio_duration": round(self.total_audio_duration, 2),
            "average_duration": round(
                self.total_audio_duration / max(1, self.transcription_count), 2
            ),
            "initialized": self.initialized,
            "models": {
                "asr": self.asr_model is not None,
                "vad": self.vad_model is not None,
                "punc": self.punc_model is not None,
                "streaming": self.streaming_model is not None,
            },
        }


def create_engine(**kwargs) -> HanziASR:
    """
    創建 Hanzi-ASR 引擎的便捷函數

    Args:
        **kwargs: 傳遞給 HanziASR 的參數

    Returns:
        HanziASR 實例

    使用範例：
        >>> from hanzi_asr import create_engine
        >>> asr = create_engine(convert_traditional=True)
        >>> asr.initialize()
    """
    return HanziASR(**kwargs)
