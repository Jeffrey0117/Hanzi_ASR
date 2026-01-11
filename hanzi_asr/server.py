#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hanzi-ASR 服務器
通過 stdin/stdout 進行 IPC 通信，適用於 Electron 等應用整合
"""

import sys
import json
import os
import logging
import traceback
import signal
import tempfile

from .engine import HanziASR

# 設置日誌
def get_log_path():
    if "HANZI_ASR_LOG_DIR" in os.environ:
        log_dir = os.environ["HANZI_ASR_LOG_DIR"]
    elif "ELECTRON_USER_DATA" in os.environ:
        log_dir = os.path.join(os.environ["ELECTRON_USER_DATA"], "logs")
    else:
        log_dir = os.path.join(tempfile.gettempdir(), "hanzi_asr_logs")

    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, "hanzi_asr_server.log")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(get_log_path(), encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


class HanziASRServer:
    """Hanzi-ASR IPC 服務器"""

    def __init__(self, **engine_kwargs):
        self.engine = HanziASR(**engine_kwargs)
        self.running = True

        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, signum, frame):
        logger.info(f"收到信號 {signum}，準備退出...")
        self.running = False

    def _send_response(self, response: dict):
        """發送 JSON 響應"""
        print(json.dumps(response, ensure_ascii=False))
        sys.stdout.flush()

    def run(self):
        """運行服務器主循環"""
        logger.info("Hanzi-ASR 服務器啟動")

        # 初始化模型
        init_result = self.engine.initialize()
        self._send_response(init_result)

        while self.running:
            try:
                line = sys.stdin.readline()
                if not line:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    command = json.loads(line)
                except json.JSONDecodeError:
                    self._send_response({"success": False, "error": "無效的 JSON 命令"})
                    continue

                result = self._handle_command(command)
                self._send_response(result)

                if command.get("action") == "exit":
                    break

            except KeyboardInterrupt:
                break
            except Exception as e:
                self._send_response({
                    "success": False,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                })

        logger.info("Hanzi-ASR 服務器退出")

    def _handle_command(self, command: dict) -> dict:
        """處理命令"""
        action = command.get("action")

        if action == "transcribe":
            return self.engine.transcribe(
                audio_path=command.get("audio_path"),
                batch_size_s=command.get("batch_size_s", 30),
                hotword=command.get("hotword", ""),
            )

        elif action == "streaming_start":
            return self.engine.streaming_start()

        elif action == "streaming_feed":
            import base64
            audio_chunk = base64.b64decode(command.get("audio_chunk", ""))
            is_final = command.get("is_final", False)
            return self.engine.streaming_feed(audio_chunk, is_final)

        elif action == "streaming_end":
            return self.engine.streaming_end()

        elif action == "status":
            return {
                "success": True,
                "initialized": self.engine.initialized,
                "stats": self.engine.get_stats(),
            }

        elif action == "exit":
            return {"success": True, "message": "服務器退出"}

        else:
            return {"success": False, "error": f"未知命令: {action}"}


def main():
    """服務器入口點"""
    import argparse

    parser = argparse.ArgumentParser(description="Hanzi-ASR Server")
    parser.add_argument("--device", default="cpu", help="運算設備 (cpu/cuda)")
    parser.add_argument("--ncpu", type=int, default=None, help="CPU 線程數")
    parser.add_argument("--no-vad", action="store_true", help="禁用 VAD")
    parser.add_argument("--no-punc", action="store_true", help="禁用標點恢復")
    parser.add_argument("--traditional", action="store_true", help="輸出繁體中文")

    args = parser.parse_args()

    server = HanziASRServer(
        device=args.device,
        ncpu=args.ncpu,
        use_vad=not args.no_vad,
        use_punc=not args.no_punc,
        convert_traditional=args.traditional,
    )
    server.run()


if __name__ == "__main__":
    main()
