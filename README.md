# 115-1Programming
for i in range(10):
    print(i)

## YouTube 手勢控制

`youtube_gesture_control.py` 使用 MediaPipe 手部關鍵點辨識手勢，並以鍵盤快捷鍵控制已開啟的 YouTube：

| 手勢 | 功能 |
| --- | --- |
| I love you（拇指、食指、小指伸直） | 開始／取消控制 |
| Pointing up（食指伸直） | 傳送 `k`，播放／暫停 |
| Thumb up | 傳送右方向鍵，快轉 5 秒 |
| Thumb down | 傳送左方向鍵，倒轉 5 秒 |

### 執行方式

1. 在 Anaconda Prompt 啟用環境：`conda activate iem_python`。
2. 若環境缺少套件，於該環境安裝：`python -m pip install opencv-python mediapipe pyautogui`。
3. 確認 Chrome 已開啟 YouTube，再執行：`python youtube_gesture_control.py`。
4. 將攝影機預覽與 Chrome 視窗並排，點一下 YouTube 播放器或頁面空白處（不要點搜尋欄），讓 Chrome 保持作用中；之後以 I love you 手勢開啟控制。辨識手勢及控制狀態會顯示在預覽畫面左下角。點播放器可能會先切換一次播放狀態。
5. 再比一次 I love you 即可取消控制；關閉攝影機預覽視窗可結束程式（若預覽視窗在作用中，也可按 `q`）。

程式第一次執行會從 Google Storage 下載 MediaPipe 手部模型並快取至 `~/.mediapipe/models/`。YouTube 需保持作用中，因為快捷鍵會送到目前作用中的視窗。

## 俄羅斯方塊 AI Bot

`tetris_ai_bot.py` 使用 MSS 擷取遊戲視窗，依棋盤暗色矩形自動找出 10×20 棋盤，再依格線校正取樣座標。方塊與 NEXT 以 HSV 多像素遮罩辨識；AI 使用碰撞／消行模擬及 beam search 評估目前方塊與最多三個 NEXT。

1. 在 `iem_python` 環境執行 `python tetris_ai_bot.py --debug`，先確認格線、目前方塊、NEXT 佇列及矩陣辨識正確。
2. 確認遊戲視窗有鍵盤焦點、遊戲未暫停且 NEXT 顯示三個方塊後，執行 `python tetris_ai_bot.py --play`。
3. 若缺少 `mss`、`numpy`、`opencv` 或 `pyautogui`，程式會在 `iem_python` 環境中透過 conda-forge 安裝缺少套件並重新啟動。視窗移動／縮放後會定期重新定位；辨識或落地驗證失敗時會停止，不會繼續盲目操作。

`--play` 會送出方向鍵、`Space` 硬降；可把滑鼠移到螢幕左上角觸發 PyAutoGUI 緊急停止。若遊戲版面或 NEXT 區位置和範例不同，請先檢查 `tetris_ai_bot.py` 的 `_next_roi()` 比例及 `HSV_RANGES`，不要未經 `--debug` 驗證就開始自動遊玩。
