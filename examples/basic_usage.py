#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hanzi-ASR 基本使用範例
"""

from hanzi_asr import create_engine


def main():
    # 創建引擎（啟用繁體輸出）
    print("正在創建 Hanzi-ASR 引擎...")
    asr = create_engine(convert_traditional=True)

    # 初始化（並行載入模型）
    print("正在初始化模型（這可能需要一些時間）...")
    result = asr.initialize()

    if not result["success"]:
        print(f"初始化失敗: {result['error']}")
        return

    print(f"初始化成功！{result['message']}")

    # 轉錄音頻
    audio_path = "test.wav"  # 替換為你的音頻文件
    print(f"\n正在轉錄: {audio_path}")

    result = asr.transcribe(audio_path)

    if result["success"]:
        print(f"\n識別結果: {result['text']}")
        print(f"音頻時長: {result['duration']:.2f} 秒")
        print(f"處理時間: {result['process_time']:.2f} 秒")
        print(f"RTF: {result['rtf']:.3f}")
    else:
        print(f"轉錄失敗: {result['error']}")

    # 查看統計
    stats = asr.get_stats()
    print(f"\n統計信息: {stats}")


if __name__ == "__main__":
    main()
