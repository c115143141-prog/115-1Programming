"""以螢幕影像辨識並遊玩 10x20 俄羅斯方塊。

預設為觀察模式，不會送出按鍵。先執行：
    python tetris_ai_bot.py --debug
確認棋盤、目前方塊及 NEXT 辨識正確後，再執行：
    python tetris_ai_bot.py --play
"""

from __future__ import annotations

import heapq
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


CONDA_ENV_NAME = "iem_python"
REQUIRED_MODULES = {
    "mss": "mss",
    "numpy": "numpy",
    "cv2": "opencv",
    "pyautogui": "pyautogui",
}


def install_missing_dependencies() -> None:
    """必要套件缺少時，使用 conda-forge 安裝到 iem_python 後重啟。"""
    missing_modules = [
        module
        for module in REQUIRED_MODULES
        if importlib.util.find_spec(module) is None
    ]
    if not missing_modules:
        return
    missing_packages = [REQUIRED_MODULES[module] for module in missing_modules]

    if os.environ.get("TETRIS_BOT_INSTALL_RESTARTED") == "1":
        raise SystemExit(
            f"套件安裝後仍缺少 {', '.join(missing_packages)}；請查看 conda 安裝訊息。"
        )

    active_environment = os.environ.get("CONDA_DEFAULT_ENV")
    prefix_name = Path(sys.prefix).name
    if active_environment != CONDA_ENV_NAME and prefix_name != CONDA_ENV_NAME:
        raise SystemExit(
            f"缺少套件：{', '.join(missing_packages)}。請先執行 `conda activate "
            f"{CONDA_ENV_NAME}`，再重新執行本程式。"
        )

    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        raise SystemExit(
            f"缺少套件：{', '.join(missing_packages)}，而且找不到 conda。請在 Anaconda "
            f"Prompt 啟用 {CONDA_ENV_NAME} 環境後再執行。"
        )

    packages = missing_packages
    command = [
        conda,
        "install",
        "--name",
        CONDA_ENV_NAME,
        "--channel",
        "conda-forge",
        "--yes",
        *packages,
    ]
    if os.name == "nt" and Path(conda).suffix.lower() in (".bat", ".cmd"):
        command = ["cmd", "/c", subprocess.list2cmdline(command)]

    print("缺少必要套件，正在使用 conda-forge 安裝：", ", ".join(packages))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise SystemExit("conda 安裝失敗，請檢查環境及網路後重試。")

    os.environ["TETRIS_BOT_INSTALL_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])


install_missing_dependencies()

import cv2
import mss
import numpy as np
import pyautogui


# ---------------------------------------------------------------------------
# 可依遊戲設定調整的參數
# ---------------------------------------------------------------------------
ROWS = 20
COLS = 10
EXPECTED_NEXT_COUNT = 3
SEARCH_DEPTH = 4               # 目前方塊 + 最多 3 個 NEXT
BEAM_WIDTH = 14                 # 多步搜尋的分支上限
START_DELAY = 5                 # --play 啟動後切回遊戲的秒數
KEY_DELAY = 0.045
VERIFY_DELAY = 0.16
SETTLE_DELAY = 0.65             # 等待硬降及消行動畫
RETRY_DELAY = 0.20
RETRY_COUNT = 3
FULL_SCREEN_RECALIBRATE_SECONDS = 12.0
DEBUG_WINDOW = "Tetris AI - vision debug"

KEYS = {
    "left": "left",
    "right": "right",
    "rotate": "up",
    "soft_drop": "down",
    "hard_drop": "space",
}
HARD_DROP_ENABLED = True

# HSV 範圍使用 OpenCV 色相 0..179；同一類可設定多個範圍（紅色跨越 0 度）。
# 取樣會忽略低飽和度及暗色像素，並以格子中央區域的多像素多數決判色。
HSV_RANGES = {
    "I": [((78, 65, 45), (102, 255, 255))],       # 青色
    "J": [((101, 65, 45), (126, 255, 255))],      # 藍色
    "L": [((8, 70, 50), (21, 255, 255))],         # 橘色
    "O": [((22, 65, 55), (39, 255, 255))],        # 黃色
    "S": [((40, 60, 40), (79, 255, 255))],        # 綠色
    "T": [((127, 55, 45), (169, 255, 255))],      # 紫色
    "Z": [((0, 70, 45), (9, 255, 255)), ((171, 70, 45), (179, 255, 255))],
}

SHAPES = {
    "I": [[1, 1, 1, 1]],
    "O": [[1, 1], [1, 1]],
    "T": [[0, 1, 0], [1, 1, 1]],
    "S": [[0, 1, 1], [1, 1, 0]],
    "Z": [[1, 1, 0], [0, 1, 1]],
    "J": [[1, 0, 0], [1, 1, 1]],
    "L": [[0, 0, 1], [1, 1, 1]],
}


@dataclass(frozen=True)
class Rect:
    """螢幕影像座標中的矩形。"""

    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


@dataclass
class GridCalibration:
    """棋盤格線位置；邊界座標分別有 11 個及 21 個。"""

    x_edges: list[int]
    y_edges: list[int]

    @property
    def cell_width(self) -> float:
        return (self.x_edges[-1] - self.x_edges[0]) / COLS

    @property
    def cell_height(self) -> float:
        return (self.y_edges[-1] - self.y_edges[0]) / ROWS


@dataclass
class PieceObservation:
    kind: str
    rotation: int
    row: int
    col: int
    confidence: float


@dataclass
class Move:
    rotation: int
    col: int
    row: int
    lines_cleared: int
    score: float
    final_board: list[list[int]]


@dataclass
class GameObservation:
    image: np.ndarray
    board_rect: Rect
    grid: GridCalibration
    color_grid: list[list[str | None]]
    color_confidence: list[list[float]]
    board: list[list[int]]
    current_piece: PieceObservation
    next_pieces: list[str]
    ghost_cells: list[tuple[int, int]] | None


# ---------------------------------------------------------------------------
# 螢幕擷取、棋盤自動定位及格線校正
# ---------------------------------------------------------------------------
def capture_screen(
    screen_capture: mss.mss,
    region: dict[str, int] | None = None,
    monitor_index: int = 1,
) -> np.ndarray:
    """使用 MSS 擷取指定區域；region 為 None 時才擷取整個指定螢幕。"""
    if region is None:
        monitors = screen_capture.monitors
        if monitor_index < 1 or monitor_index >= len(monitors):
            raise ValueError(
                f"螢幕編號 {monitor_index} 不存在；可用範圍為 1..{len(monitors) - 1}。"
            )
        region = monitors[monitor_index]
    # MSS 回傳 BGRA，OpenCV 使用 BGR。
    return np.asarray(screen_capture.grab(region), dtype=np.uint8)[:, :, :3].copy()


def detect_board(image: np.ndarray) -> Rect | None:
    """以大型深色矩形及 10x20 長寬比例自動找出棋盤內框。"""
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 棋盤格線比黑色格底亮，但仍是深色；closing 可連起格線間的細小斷點。
    dark = cv2.inRange(gray, 0, 72)
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=1
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    image_height, image_width = gray.shape
    image_area = image_height * image_width
    candidates: list[tuple[float, Rect]] = []

    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if width < max(70, int(image_width * 0.07)):
            continue
        if height < max(130, int(image_height * 0.34)):
            continue
        if area < max(18000, int(image_area * 0.035)):
            continue

        ratio = width / max(height, 1)
        # 正方形格子的 10 欄 x 20 列棋盤，外框比值約 0.5。
        if not 0.38 <= ratio <= 0.66:
            continue
        center_x = x + width / 2
        if abs(center_x - image_width / 2) > image_width * 0.38:
            continue

        aspect_error = abs(ratio - 0.5)
        size_reward = area / max(image_area, 1)
        center_error = abs(center_x - image_width / 2) / max(image_width, 1)
        score = aspect_error * 3.0 + center_error - size_reward * 0.08
        candidates.append((score, Rect(x, y, width, height)))

    if not candidates:
        return None
    return min(candidates, key=lambda candidate: candidate[0])[1]


def _snap_grid_edges(profile: np.ndarray, start: int, end: int, count: int) -> list[int]:
    """在依棋盤比例預測的位置附近找格線梯度峰值。"""
    pitch = (end - start) / count
    edges = []
    for index in range(count + 1):
        expected = start + index * pitch
        radius = max(2, int(round(pitch * 0.13)))
        left = max(0, int(round(expected)) - radius)
        right = min(len(profile), int(round(expected)) + radius + 1)
        if right <= left:
            edges.append(int(round(expected)))
            continue
        local = profile[left:right]
        peak = left + int(np.argmax(local))
        # 低梯度時保留幾何預測，避免把方塊邊緣吸成格線。
        if float(np.max(local)) < float(np.mean(profile) + np.std(profile) * 0.15):
            peak = int(round(expected))
        edges.append(peak)

    # 將不合理的峰值間距拉回幾何格距，保持單調且每格大小一致。
    if len(edges) != count + 1 or any(edges[i + 1] <= edges[i] for i in range(count)):
        return [int(round(start + i * pitch)) for i in range(count + 1)]
    actual_pitches = np.diff(edges)
    if np.min(actual_pitches) < pitch * 0.68 or np.max(actual_pitches) > pitch * 1.32:
        return [int(round(start + i * pitch)) for i in range(count + 1)]
    return edges


def calibrate_grid(image: np.ndarray, board_rect: Rect) -> GridCalibration:
    """依棋盤矩形與影像格線梯度自動校正每格寬、高及中心座標。"""
    x0 = max(0, board_rect.x)
    y0 = max(0, board_rect.y)
    x1 = min(image.shape[1], board_rect.right)
    y1 = min(image.shape[0], board_rect.bottom)
    roi = image[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[1] < COLS * 8 or roi.shape[0] < ROWS * 8:
        raise ValueError("棋盤 ROI 太小，無法校正格線。")

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    grad_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    y_band = grad_x[int(gray.shape[0] * 0.06):int(gray.shape[0] * 0.94), :]
    x_band = grad_y[:, int(gray.shape[1] * 0.06):int(gray.shape[1] * 0.94)]
    x_profile = cv2.GaussianBlur(
        np.sum(y_band, axis=0, dtype=np.float32).reshape(1, -1), (1, 5), 0
    ).ravel()
    y_profile = cv2.GaussianBlur(
        np.sum(x_band, axis=1, dtype=np.float32).reshape(-1, 1), (5, 1), 0
    ).ravel()

    x_edges = _snap_grid_edges(x_profile, 0, roi.shape[1] - 1, COLS)
    y_edges = _snap_grid_edges(y_profile, 0, roi.shape[0] - 1, ROWS)
    x_edges = [edge + x0 for edge in x_edges]
    y_edges = [edge + y0 for edge in y_edges]

    grid = GridCalibration(x_edges, y_edges)
    ratio = grid.cell_width / max(grid.cell_height, 1e-6)
    if not 0.68 <= ratio <= 1.38:
        raise ValueError(
            f"格子校正結果不合理（寬高比 {ratio:.2f}）；請確認遊戲未被裁切或變形。"
        )
    return grid


def _next_roi(board_rect: Rect, image_shape: tuple[int, ...]) -> Rect:
    """依參考畫面預覽區位於棋盤右側的配置推算 NEXT ROI。"""
    image_height, image_width = image_shape[:2]
    cell_width = board_rect.width / COLS
    x1 = int(round(board_rect.right + board_rect.width * 0.16))
    # 參考畫面的 NEXT 框右緣約在棋盤右側 0.8 個棋盤寬，避免吃到旁邊背景插畫。
    x2 = int(round(board_rect.right + board_rect.width * 0.80))
    y1 = int(round(board_rect.y + board_rect.height * 0.035))
    y2 = int(round(board_rect.y + board_rect.height * 0.55))
    x1 = max(0, min(image_width - 1, x1))
    x2 = max(x1 + 1, min(image_width, x2))
    y1 = max(0, min(image_height - 1, y1))
    y2 = max(y1 + 1, min(image_height, y2))
    # 小螢幕或不同版面時仍回傳合法 ROI，辨識不足時由呼叫端安全停止。
    if cell_width <= 0:
        return Rect(x1, y1, 1, 1)
    return Rect(x1, y1, x2 - x1, y2 - y1)


def calculate_capture_region(board_rect_global: Rect, monitor: dict[str, int]) -> dict[str, int]:
    """建立含棋盤及 NEXT 的小範圍擷取區，而非反覆截取整個桌面。"""
    local_board = Rect(
        board_rect_global.x - monitor["left"],
        board_rect_global.y - monitor["top"],
        board_rect_global.width,
        board_rect_global.height,
    )
    next_rect = _next_roi(local_board, (monitor["height"], monitor["width"], 3))
    pad = max(4, int(round(local_board.width / COLS * 0.2)))
    left = max(0, min(local_board.x - pad, next_rect.x - pad))
    top = max(0, min(local_board.y - pad, next_rect.y - pad))
    right = min(monitor["width"], max(local_board.right + pad, next_rect.right + pad))
    bottom = min(monitor["height"], max(local_board.bottom + pad, next_rect.bottom + pad))
    return {
        "left": monitor["left"] + left,
        "top": monitor["top"] + top,
        "width": max(1, right - left),
        "height": max(1, bottom - top),
    }


# ---------------------------------------------------------------------------
# HSV 方塊顏色、棋盤、目前方塊、NEXT 及 Ghost Piece 辨識
# ---------------------------------------------------------------------------
def _color_mask(hsv_image: np.ndarray, piece_type: str) -> np.ndarray:
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for low, high in HSV_RANGES[piece_type]:
        part = cv2.inRange(
            hsv_image,
            np.asarray(low, dtype=np.uint8),
            np.asarray(high, dtype=np.uint8),
        )
        cv2.bitwise_or(mask, part, dst=mask)
    return mask


def detect_colors(
    image: np.ndarray,
    grid: GridCalibration,
) -> tuple[list[list[str | None]], list[list[float]]]:
    """對每格中央多像素取樣，以 HSV 遮罩多數決辨識七種方塊顏色。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {piece: _color_mask(hsv, piece) for piece in HSV_RANGES}
    color_grid: list[list[str | None]] = []
    confidence_grid: list[list[float]] = []

    for row in range(ROWS):
        color_line: list[str | None] = []
        confidence_line: list[float] = []
        y0, y1 = grid.y_edges[row], grid.y_edges[row + 1]
        cell_height = y1 - y0
        for col in range(COLS):
            x0, x1 = grid.x_edges[col], grid.x_edges[col + 1]
            cell_width = x1 - x0
            inset_x = max(1, int(cell_width * 0.22))
            inset_y = max(1, int(cell_height * 0.22))
            sx0, sx1 = x0 + inset_x, x1 - inset_x
            sy0, sy1 = y0 + inset_y, y1 - inset_y
            sx0, sx1 = max(0, sx0), min(image.shape[1], max(sx0 + 1, sx1))
            sy0, sy1 = max(0, sy0), min(image.shape[0], max(sy0 + 1, sy1))
            sample_area = max(1, (sx1 - sx0) * (sy1 - sy0))

            votes = {
                piece: int(cv2.countNonZero(mask[sy0:sy1, sx0:sx1]))
                for piece, mask in masks.items()
            }
            winner = max(votes, key=votes.get)
            winning_ratio = votes[winner] / sample_area
            if votes[winner] >= max(8, int(sample_area * 0.13)):
                color_line.append(winner)
                confidence_line.append(float(winning_ratio))
            else:
                color_line.append(None)
                confidence_line.append(0.0)
        color_grid.append(color_line)
        confidence_grid.append(confidence_line)
    return color_grid, confidence_grid


def _trim_shape(shape: list[list[int]]) -> list[list[int]]:
    rows = [row[:] for row in shape]
    while rows and not any(rows[0]):
        rows.pop(0)
    while rows and not any(rows[-1]):
        rows.pop()
    if not rows:
        return []
    left = 0
    right = len(rows[0])
    while left < right and not any(row[left] for row in rows):
        left += 1
    while right > left and not any(row[right - 1] for row in rows):
        right -= 1
    return [row[left:right] for row in rows]


def rotate_piece(shape: list[list[int]], turns: int = 1) -> list[list[int]]:
    """將方塊順時針旋轉指定次數並裁掉全空列、全空欄。"""
    result = _trim_shape(shape)
    for _ in range(turns % 4):
        result = [list(row) for row in zip(*result[::-1])]
        result = _trim_shape(result)
    return result


def _all_rotations(piece_type: str) -> list[list[list[int]]]:
    rotations: list[list[list[int]]] = []
    shape = _trim_shape(SHAPES[piece_type])
    for _ in range(4):
        if shape not in rotations:
            rotations.append(shape)
        shape = rotate_piece(shape)
    return rotations


def detect_current_piece(
    color_grid: list[list[str | None]],
    confidence_grid: list[list[float]] | None = None,
) -> PieceObservation | None:
    """在棋盤上尋找由同色四格組成且最靠近頂端的標準方塊。"""
    candidates: list[tuple[tuple[float, float, float], PieceObservation]] = []
    for piece_type in SHAPES:
        for rotation, shape in enumerate(_all_rotations(piece_type)):
            shape_height, shape_width = len(shape), len(shape[0])
            for row in range(ROWS - shape_height + 1):
                for col in range(COLS - shape_width + 1):
                    cells = [
                        (row + r, col + c)
                        for r, line in enumerate(shape)
                        for c, filled in enumerate(line)
                        if filled
                    ]
                    if not cells or any(color_grid[r][c] != piece_type for r, c in cells):
                        continue
                    confidence = 1.0
                    if confidence_grid is not None:
                        confidence = sum(confidence_grid[r][c] for r, c in cells) / len(cells)
                    center_error = abs((col + shape_width / 2) - COLS / 2)
                    # 最上方的同色四格優先；再用顏色信心及中心距離打破平手。
                    rank = (float(row), -confidence, center_error)
                    candidates.append(
                        (
                            rank,
                            PieceObservation(piece_type, rotation, row, col, confidence),
                        )
                    )

    if not candidates:
        return None
    candidates.sort(key=lambda candidate: candidate[0])
    best_rank, best_piece = candidates[0]
    for rank, piece in candidates[1:]:
        if rank[0] != best_rank[0]:
            break
        if (
            rank[1] <= best_rank[1] + 0.08
            and (piece.kind, piece.row, piece.col)
            != (best_piece.kind, best_piece.row, best_piece.col)
        ):
            # 同一最上列有多個同樣可信的候選，不能猜目前方塊是哪一個。
            return None
    return best_piece


def get_board_state(
    color_grid: list[list[str | None]],
    current_piece: PieceObservation | None = None,
    ghost_cells: list[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """將顏色格轉成 20x10 盤面；活動方塊及 Ghost 不算固定堆疊。"""
    board = [[1 if color_grid[row][col] is not None else 0 for col in range(COLS)]
             for row in range(ROWS)]
    if current_piece is not None:
        shape = _all_rotations(current_piece.kind)[current_piece.rotation]
        for r, line in enumerate(shape):
            for c, filled in enumerate(line):
                if filled:
                    y, x = current_piece.row + r, current_piece.col + c
                    if 0 <= y < ROWS and 0 <= x < COLS:
                        board[y][x] = 0
    for row, col in ghost_cells or []:
        if 0 <= row < ROWS and 0 <= col < COLS:
            board[row][col] = 0
    return board


def _components_for_preview(
    mask: np.ndarray,
    tile_width: float,
    tile_height: float,
) -> list[tuple[float, float, int, int, int, int, int]]:
    """找 NEXT 遮罩中的方塊色塊元件，並合併因格線分開的相鄰格。"""
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    count, _, stats, centers = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    min_area = max(10, int(tile_width * tile_height * 0.10))
    nodes = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < min_area:
            continue
        cx, cy = centers[label]
        nodes.append((float(cx), float(cy), x, y, width, height, area))
    if len(nodes) < 2:
        return nodes

    parent = list(range(len(nodes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first in range(len(nodes)):
        for second in range(first + 1, len(nodes)):
            dx = abs(nodes[first][0] - nodes[second][0]) / max(tile_width, 1.0)
            dy = abs(nodes[first][1] - nodes[second][1]) / max(tile_height, 1.0)
            if dx <= 1.55 and dy <= 1.55:
                root_a, root_b = find(first), find(second)
                if root_a != root_b:
                    parent[root_b] = root_a

    grouped: dict[int, list[tuple[float, float, int, int, int, int, int]]] = {}
    for index, node in enumerate(nodes):
        grouped.setdefault(find(index), []).append(node)

    result = []
    cell_area = tile_width * tile_height
    for group in grouped.values():
        x0 = min(node[2] for node in group)
        y0 = min(node[3] for node in group)
        x1 = max(node[2] + node[4] for node in group)
        y1 = max(node[3] + node[5] for node in group)
        area = sum(node[6] for node in group)
        if area < cell_area * 1.20:
            continue
        if x1 - x0 < tile_width * 0.45 or y1 - y0 < tile_height * 0.45:
            continue
        cx = sum(node[0] * node[6] for node in group) / max(area, 1)
        cy = sum(node[1] * node[6] for node in group) / max(area, 1)
        result.append((cx, cy, x0, y0, x1 - x0, y1 - y0, area))
    return result


def detect_next_pieces(
    image: np.ndarray,
    board_rect: Rect,
    grid: GridCalibration,
    max_pieces: int = 5,
) -> list[str]:
    """從棋盤右側 NEXT 區以 HSV 色塊群組辨識並依垂直順序回傳佇列。"""
    roi_rect = _next_roi(board_rect, image.shape)
    roi = image[
        roi_rect.y:roi_rect.bottom,
        roi_rect.x:roi_rect.right,
    ]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    tile_width = grid.cell_width * 0.78
    tile_height = grid.cell_height * 0.78
    pieces_with_y: list[tuple[float, str]] = []

    for piece_type in SHAPES:
        mask = _color_mask(hsv, piece_type)
        components = _components_for_preview(mask, tile_width, tile_height)
        for component in components:
            center_y = component[1] + roi_rect.y
            pieces_with_y.append((center_y, piece_type))

    # 按 NEXT 從上到下的視覺順序建立佇列，最多保留畫面可辨識的方塊數。
    pieces_with_y.sort(key=lambda item: item[0])
    queue: list[str] = []
    last_y_by_type_group: list[float] = []
    for center_y, piece_type in pieces_with_y:
        # 同一個色塊群組只會產生一筆；相鄰形狀若落在同一高度，以色塊位置排序。
        if queue and piece_type == queue[-1] and abs(center_y - last_y_by_type_group[-1]) < tile_height * 0.55:
            continue
        queue.append(piece_type)
        last_y_by_type_group.append(center_y)
    return queue[:max_pieces]


def check_collision(
    board: list[list[int]],
    shape: list[list[int]],
    row: int,
    col: int,
    allow_above: bool = False,
) -> bool:
    """檢查越界、底部及已堆疊方塊碰撞；回傳 True 代表碰撞。"""
    for r, line in enumerate(shape):
        for c, filled in enumerate(line):
            if not filled:
                continue
            y, x = row + r, col + c
            if x < 0 or x >= COLS or y >= ROWS:
                return True
            if y < 0:
                if allow_above:
                    continue
                return True
            if board[y][x]:
                return True
    return False


def calculate_drop_position(
    board: list[list[int]],
    shape: list[list[int]],
    row: int,
    col: int,
    allow_above: bool = True,
) -> int | None:
    """從目前列開始垂直下降，回傳最後可放置列；碰撞或出界則回傳 None。"""
    if check_collision(board, shape, row, col, allow_above=allow_above):
        return None
    while not check_collision(board, shape, row + 1, col, allow_above=allow_above):
        row += 1
    return row


def clear_lines(board: list[list[int]]) -> tuple[list[list[int]], int]:
    """移除滿列並在頂端補空列；不修改原盤面。"""
    remaining = [row[:] for row in board if not all(row)]
    cleared = ROWS - len(remaining)
    return [[0] * COLS for _ in range(cleared)] + remaining, cleared


def _place_shape(
    board: list[list[int]], shape: list[list[int]], row: int, col: int
) -> list[list[int]] | None:
    if check_collision(board, shape, row, col, allow_above=False):
        return None
    result = deepcopy(board)
    for r, line in enumerate(shape):
        for c, filled in enumerate(line):
            if filled:
                result[row + r][col + c] = 1
    return result


def place_and_clear(
    board: list[list[int]],
    shape: list[list[int]],
    row: int,
    col: int,
) -> tuple[list[list[int]] | None, int]:
    """模擬放置並消除滿列。碰撞時回傳 (None, 0)。"""
    placed = _place_shape(board, shape, row, col)
    if placed is None:
        return None, 0
    return clear_lines(placed)


def _column_heights(board: list[list[int]]) -> list[int]:
    heights = []
    for col in range(COLS):
        first = next((row for row in range(ROWS) if board[row][col]), ROWS)
        heights.append(ROWS - first)
    return heights


def _count_holes(board: list[list[int]]) -> int:
    holes = 0
    for col in range(COLS):
        seen_block = False
        for row in range(ROWS):
            if board[row][col]:
                seen_block = True
            elif seen_block:
                holes += 1
    return holes


def _well_depths(heights: list[int]) -> list[int]:
    depths = []
    for col, height in enumerate(heights):
        left = heights[col - 1] if col > 0 else ROWS
        right = heights[col + 1] if col < COLS - 1 else ROWS
        depths.append(max(0, min(left, right) - height))
    return depths


def evaluate_board(board: list[list[int]], lines_cleared: int = 0) -> float:
    """依消行、堆疊高度、洞、井、起伏及四消井評估棋盤（分數愈高愈好）。"""
    heights = _column_heights(board)
    aggregate_height = sum(heights)
    maximum_height = max(heights, default=0)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(COLS - 1))
    roughness = sum((heights[i] - heights[i + 1]) ** 2 for i in range(COLS - 1))
    holes = _count_holes(board)
    wells = _well_depths(heights)
    well_penalty = sum(depth * (depth + 1) / 2 for depth in wells)

    # 若只剩一條深井且沒有洞，保留 I 方塊做四行消除有少量額外價值。
    deep_well = max(wells, default=0)
    tetris_setup_bonus = 0.0
    if holes == 0 and deep_well >= 4 and maximum_height < ROWS - 3:
        tetris_setup_bonus = min(deep_well, 8) * 0.55

    line_rewards = (0.0, 1.0, 3.0, 5.4, 8.5)
    line_reward = line_rewards[min(max(lines_cleared, 0), 4)] * 6.0
    return (
        line_reward
        - 0.43 * aggregate_height
        - 0.78 * maximum_height
        - 7.5 * holes
        - 0.42 * well_penalty
        - 0.62 * bumpiness
        - 0.075 * roughness
        + tetris_setup_bonus
    )


def _enumerate_moves(board: list[list[int]], piece_type: str) -> list[Move]:
    moves = []
    for rotation, shape in enumerate(_all_rotations(piece_type)):
        width = len(shape[0])
        for col in range(COLS - width + 1):
            row = calculate_drop_position(
                board,
                shape,
                -len(shape),
                col,
                allow_above=True,
            )
            if row is None or row < 0:
                continue
            new_board, cleared = place_and_clear(board, shape, row, col)
            if new_board is None:
                continue
            moves.append(
                Move(
                    rotation=rotation,
                    col=col,
                    row=row,
                    lines_cleared=cleared,
                    score=evaluate_board(new_board, cleared),
                    final_board=new_board,
                )
            )
    return moves


def find_best_move(
    board: list[list[int]],
    current_piece: str,
    next_pieces: list[str],
    search_depth: int = SEARCH_DEPTH,
    beam_width: int = BEAM_WIDTH,
) -> Move | None:
    """以 beam search 評估目前方塊及 NEXT 序列，回傳最佳第一步。"""
    sequence = [current_piece, *next_pieces[:max(0, search_depth - 1)]]
    beam: list[tuple[float, int, list[list[int]], Move | None]] = [
        (0.0, 0, deepcopy(board), None)
    ]
    serial = 1

    for depth, piece_type in enumerate(sequence):
        candidates: list[tuple[float, int, list[list[int]], Move | None]] = []
        discount = 0.82 ** depth
        for previous_score, _, previous_board, root_move in beam:
            for move in _enumerate_moves(previous_board, piece_type):
                first_move = move if root_move is None else root_move
                score = previous_score + discount * move.score
                candidates.append((score, serial, move.final_board, first_move))
                serial += 1

        if not candidates:
            # 未來預覽方塊在某分支無處可放；保留前一層合法分支，避免盲目放置。
            break
        beam = heapq.nlargest(
            max(1, beam_width),
            candidates,
            key=lambda state: (state[0], -state[1]),
        )

    if not beam:
        return None
    best_score, _, _, best_root = max(beam, key=lambda state: state[0])
    if best_root is None:
        return None
    return Move(
        rotation=best_root.rotation,
        col=best_root.col,
        row=best_root.row,
        lines_cleared=best_root.lines_cleared,
        score=best_score,
        final_board=best_root.final_board,
    )


def _ring_color_ratio(
    hsv_image: np.ndarray,
    grid: GridCalibration,
    row: int,
    col: int,
    piece_type: str,
) -> float:
    y0, y1 = grid.y_edges[row], grid.y_edges[row + 1]
    x0, x1 = grid.x_edges[col], grid.x_edges[col + 1]
    cell = hsv_image[y0:y1, x0:x1]
    if cell.size == 0:
        return 0.0
    mask = _color_mask(cell, piece_type) > 0
    height, width = mask.shape
    yy, xx = np.ogrid[:height, :width]
    outer = (
        (xx >= width * 0.12)
        & (xx < width * 0.88)
        & (yy >= height * 0.12)
        & (yy < height * 0.88)
    )
    inner = (
        (xx >= width * 0.34)
        & (xx < width * 0.66)
        & (yy >= height * 0.34)
        & (yy < height * 0.66)
    )
    ring = outer & ~inner
    total = int(np.count_nonzero(ring))
    return float(np.count_nonzero(mask & ring) / max(total, 1))


def detect_ghost_piece(
    image: np.ndarray,
    grid: GridCalibration,
    current_piece: PieceObservation,
    board: list[list[int]],
) -> list[tuple[int, int]] | None:
    """找出與活動方塊同色的空心 Ghost Piece；不將其納入固定盤面。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    rotations = _all_rotations(current_piece.kind)
    shape = rotations[current_piece.rotation]
    placements = []
    for col in range(COLS - len(shape[0]) + 1):
        row = calculate_drop_position(board, shape, -len(shape), col, allow_above=True)
        if row is None or row < 0:
            continue
        cells = [
            (row + r, col + c)
            for r, line in enumerate(shape)
            for c, filled in enumerate(line)
            if filled
        ]
        ratios = [_ring_color_ratio(hsv, grid, r, c, current_piece.kind) for r, c in cells]
        matches = sum(ratio >= 0.035 for ratio in ratios)
        mean_ratio = sum(ratios) / max(len(ratios), 1)
        placements.append((matches, mean_ratio, cells))

    if not placements:
        return None
    matches, mean_ratio, cells = max(placements, key=lambda item: (item[0], item[1]))
    if matches >= max(2, len(cells) - 1) and mean_ratio >= 0.025:
        return cells
    return None


# ---------------------------------------------------------------------------
# NEXT ROI、螢幕位置移動後的自動重校正，以及觀察封裝
# ---------------------------------------------------------------------------
class ScreenReader:
    """初次全螢幕定位，後續擷取棋盤/NEXT 小區域並週期性重新校正。"""

    def __init__(self, screen_capture: mss.mss, monitor: dict[str, int]):
        self.screen_capture = screen_capture
        self.monitor = monitor.copy()
        self.region: dict[str, int] | None = None
        self.last_full_scan = 0.0
        if not self._refresh_full_screen():
            raise RuntimeError(
                "找不到 10x20 棋盤。請確認遊戲視窗可見、未被遮住，且比例接近 1:2。"
            )

    def _refresh_full_screen(self) -> bool:
        full = capture_screen(self.screen_capture, self.monitor)
        rect = detect_board(full)
        if rect is None:
            return False
        global_rect = Rect(
            rect.x + self.monitor["left"],
            rect.y + self.monitor["top"],
            rect.width,
            rect.height,
        )
        self.region = calculate_capture_region(global_rect, self.monitor)
        self.last_full_scan = time.monotonic()
        return True

    def observe(self) -> GameObservation | None:
        """重拍並重辨棋盤、方塊、NEXT；不確定時有限次重試後回傳 None。"""
        for attempt in range(RETRY_COUNT + 1):
            now = time.monotonic()
            if (
                self.region is None
                or now - self.last_full_scan >= FULL_SCREEN_RECALIBRATE_SECONDS
            ):
                if not self._refresh_full_screen():
                    time.sleep(RETRY_DELAY)
                    continue

            assert self.region is not None
            image = capture_screen(self.screen_capture, self.region)
            board_rect = detect_board(image)
            if board_rect is None:
                # 視窗可能已移動或縮放：用一次全螢幕擷取重新找棋盤。
                if self._refresh_full_screen():
                    time.sleep(RETRY_DELAY)
                    continue
                time.sleep(RETRY_DELAY)
                continue

            global_rect = Rect(
                board_rect.x + self.region["left"],
                board_rect.y + self.region["top"],
                board_rect.width,
                board_rect.height,
            )
            updated_region = calculate_capture_region(global_rect, self.monitor)
            if any(
                abs(updated_region[key] - self.region[key]) > 2
                for key in ("left", "top", "width", "height")
            ):
                self.region = updated_region
                image = capture_screen(self.screen_capture, self.region)
                board_rect = detect_board(image)
                if board_rect is None:
                    time.sleep(RETRY_DELAY)
                    continue

            try:
                grid = calibrate_grid(image, board_rect)
                color_grid, confidence_grid = detect_colors(image, grid)
                current_piece = detect_current_piece(color_grid, confidence_grid)
                if current_piece is None:
                    raise ValueError("無法從盤面找到可信的目前方塊（需辨識到同色四格）。")
                board = get_board_state(color_grid, current_piece)
                ghost_cells = detect_ghost_piece(image, grid, current_piece, board)
                if ghost_cells is not None:
                    board = get_board_state(color_grid, current_piece, ghost_cells)
                next_pieces = detect_next_pieces(image, board_rect, grid, max_pieces=5)
                if not next_pieces:
                    raise ValueError("NEXT 區沒有辨識到任何方塊，已停止以免盲目操作。")
                return GameObservation(
                    image=image,
                    board_rect=board_rect,
                    grid=grid,
                    color_grid=color_grid,
                    color_confidence=confidence_grid,
                    board=board,
                    current_piece=current_piece,
                    next_pieces=next_pieces,
                    ghost_cells=ghost_cells,
                )
            except ValueError as error:
                print(f"畫面辨識重試 {attempt + 1}/{RETRY_COUNT + 1}：{error}")
                if attempt < RETRY_COUNT:
                    time.sleep(RETRY_DELAY)
        return None


# ---------------------------------------------------------------------------
# AI 放置驗證及鍵盤控制
# ---------------------------------------------------------------------------
def verify_move(
    observation: GameObservation | None,
    piece_type: str | None = None,
    expected_rotation: int | None = None,
    expected_col: int | None = None,
    expected_landing_row: int | None = None,
    expected_board: list[list[int]] | None = None,
) -> bool:
    """確認旋轉、欄位、落點或硬降後棋盤與模擬結果相符。"""
    if observation is None:
        return False
    if expected_board is not None:
        return observation.board == expected_board
    current = observation.current_piece
    if piece_type is not None and current.kind != piece_type:
        return False
    if expected_rotation is not None and current.rotation != expected_rotation:
        return False
    if expected_col is not None and current.col != expected_col:
        return False
    if expected_landing_row is not None:
        shape = _all_rotations(current.kind)[current.rotation]
        actual_row = calculate_drop_position(
            observation.board,
            shape,
            current.row,
            current.col,
            allow_above=True,
        )
        if actual_row != expected_landing_row:
            return False
    return True


def execute_move(
    current_piece: PieceObservation,
    move: Move,
    observe_callback: Callable[[], GameObservation | None],
) -> tuple[bool, GameObservation | None, str]:
    """旋轉、水平移動、重新辨識驗證，再硬降及核對完整棋盤。"""
    rotations = _all_rotations(current_piece.kind)
    turns = (move.rotation - current_piece.rotation) % len(rotations)
    for _ in range(turns):
        pyautogui.press(KEYS["rotate"])
        time.sleep(KEY_DELAY)
    if turns:
        time.sleep(VERIFY_DELAY)

    observation = observe_callback()
    if not verify_move(observation, current_piece.kind, expected_rotation=move.rotation):
        return False, observation, "旋轉後方塊種類或方向不符，未落下。"
    assert observation is not None

    horizontal_distance = move.col - observation.current_piece.col
    direction = KEYS["right"] if horizontal_distance > 0 else KEYS["left"]
    for _ in range(abs(horizontal_distance)):
        pyautogui.press(direction)
        time.sleep(KEY_DELAY)
    if horizontal_distance:
        time.sleep(VERIFY_DELAY)

    observation = observe_callback()
    if not verify_move(
        observation,
        current_piece.kind,
        expected_rotation=move.rotation,
        expected_col=move.col,
        expected_landing_row=move.row,
    ):
        return False, observation, "移動後的位置或預測落點不符，未落下。"
    assert observation is not None

    target_shape = rotations[move.rotation]
    expected_ghost = {
        (move.row + r, move.col + c)
        for r, line in enumerate(target_shape)
        for c, filled in enumerate(line)
        if filled
    }
    if observation.ghost_cells is not None and set(observation.ghost_cells) != expected_ghost:
        return False, observation, "Ghost Piece 與 AI 落點不一致，未落下。"

    expected_board, _ = place_and_clear(
        observation.board, target_shape, move.row, move.col
    )
    if expected_board is None:
        return False, observation, "目標位置發生碰撞，未落下。"

    if HARD_DROP_ENABLED:
        pyautogui.press(KEYS["hard_drop"])
    else:
        # 無硬降時使用足夠次數的 soft drop；每次仍由遊戲碰撞規則限制。
        for _ in range(ROWS + len(target_shape)):
            pyautogui.press(KEYS["soft_drop"])
            time.sleep(KEY_DELAY)
    time.sleep(SETTLE_DELAY)

    after_drop = None
    for attempt in range(RETRY_COUNT + 1):
        after_drop = observe_callback()
        if verify_move(after_drop, expected_board=expected_board):
            return True, after_drop, "落地後盤面與 AI 模擬一致。"
        if attempt < RETRY_COUNT:
            time.sleep(RETRY_DELAY)
    return False, after_drop, "落地後盤面與 AI 模擬不一致，已停止。"


# ---------------------------------------------------------------------------
# 除錯顯示、終端資訊及主程式
# ---------------------------------------------------------------------------
def show_board(board: list[list[int]]) -> None:
    """列印 20x10 盤面矩陣，# 為已佔用格。"""
    print("    0123456789")
    for row, line in enumerate(board):
        print(f"{row:02d}  " + "".join("#" if cell else "." for cell in line))


def _draw_debug(observation: GameObservation, move: Move | None = None) -> np.ndarray:
    """畫出自動校正格線、格子顏色及 AI 落點，回傳除錯影像。"""
    debug = observation.image.copy()
    rect = observation.board_rect
    grid = observation.grid
    for x in grid.x_edges:
        cv2.line(debug, (x, rect.y), (x, rect.bottom), (70, 70, 70), 1)
    for y in grid.y_edges:
        cv2.line(debug, (rect.x, y), (rect.right, y), (70, 70, 70), 1)

    if move is not None:
        shape = _all_rotations(observation.current_piece.kind)[move.rotation]
        for r, line in enumerate(shape):
            for c, filled in enumerate(line):
                if not filled:
                    continue
                row, col = move.row + r, move.col + c
                x0, x1 = grid.x_edges[col], grid.x_edges[col + 1]
                y0, y1 = grid.y_edges[row], grid.y_edges[row + 1]
                cv2.rectangle(debug, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), (0, 255, 255), 2)
    return debug


def _print_observation(observation: GameObservation, move: Move | None) -> None:
    piece = observation.current_piece
    print(
        f"目前方塊：{piece.kind}；方向：{piece.rotation * 90}°；"
        f"目前座標：row={piece.row}, col={piece.col}；信心={piece.confidence:.2f}"
    )
    print(f"NEXT 佇列：{' -> '.join(observation.next_pieces)}")
    print(
        f"棋盤：{ROWS}x{COLS}；每格約 "
        f"{observation.grid.cell_width:.1f}x{observation.grid.cell_height:.1f}px；"
        f"Ghost={'有' if observation.ghost_cells is not None else '未辨識/未顯示'}"
    )
    if move is not None:
        turns = (move.rotation - observation.current_piece.rotation) % len(
            _all_rotations(observation.current_piece.kind)
        )
        print(
            f"AI 目標：row={move.row}, col={move.col}, rotation={move.rotation * 90}°；"
            f"需按旋轉 {turns} 次；預計消行={move.lines_cleared}；"
            f"多步評分={move.score:.2f}"
        )
    else:
        print("AI 找不到安全落點。")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="透過螢幕辨識遊玩的俄羅斯方塊 AI")
    parser.add_argument("--play", action="store_true", help="確認後實際送出遊戲按鍵")
    parser.add_argument("--debug", action="store_true", help="顯示影像、格線和盤面矩陣（觀察模式）")
    parser.add_argument("--monitor", type=int, default=1, help="MSS 螢幕編號，預設 1 為主螢幕")
    args = parser.parse_args()

    if args.debug and args.play:
        parser.error("--debug 是不送按鍵的觀察模式；請先單獨確認辨識，再使用 --play。")

    pyautogui.PAUSE = 0.015
    try:
        with mss.mss() as screen_capture:
            if args.monitor < 1 or args.monitor >= len(screen_capture.monitors):
                raise ValueError(
                    f"螢幕編號需介於 1 至 {len(screen_capture.monitors) - 1}。"
                )
            monitor = screen_capture.monitors[args.monitor]
            reader = ScreenReader(screen_capture, monitor)

            if args.play:
                print(
                    f"{START_DELAY} 秒後開始。請確認遊戲未暫停、Chrome/遊戲視窗有鍵盤焦點，"
                    "且棋盤與 NEXT 未被遮擋。移動滑鼠到左上角可觸發 pyautogui 緊急停止。"
                )
                time.sleep(START_DELAY)

            cached_observation: GameObservation | None = None
            move_count = 0
            while True:
                observation = cached_observation or reader.observe()
                cached_observation = None
                if observation is None:
                    print("方塊或 NEXT 辨識不可靠；停止，不再送出按鍵。")
                    return 2

                if args.play and len(observation.next_pieces) < EXPECTED_NEXT_COUNT:
                    print(
                        f"NEXT 只辨識到 {len(observation.next_pieces)} 個，"
                        f"預期至少 {EXPECTED_NEXT_COUNT} 個；停止以免 AI 使用錯誤佇列。"
                    )
                    return 2

                move = find_best_move(
                    observation.board,
                    observation.current_piece.kind,
                    observation.next_pieces,
                    search_depth=min(SEARCH_DEPTH, len(observation.next_pieces) + 1),
                    beam_width=BEAM_WIDTH,
                )
                _print_observation(observation, move)
                if args.debug:
                    show_board(observation.board)
                    cv2.imshow(DEBUG_WINDOW, _draw_debug(observation, move))
                    print("除錯視窗：按任意鍵或關閉視窗離開；此模式不會操作遊戲。")
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                    return 0

                if not args.play:
                    print("目前為觀察模式；確認辨識正確後加上 --play 才會自動操作。")
                    return 0 if move is not None else 2
                if move is None:
                    print("無安全落點，停止。")
                    return 2

                print(f"開始第 {move_count + 1} 次移動……")
                success, after_drop, message = execute_move(
                    observation.current_piece,
                    move,
                    reader.observe,
                )
                print(f"操作結果：{'成功' if success else '失敗'}；{message}")
                if not success:
                    if after_drop is not None:
                        print("實際盤面：")
                        show_board(after_drop.board)
                        print("AI 預測盤面：")
                        show_board(move.final_board)
                    return 2

                move_count += 1
                cached_observation = after_drop
    except (pyautogui.FailSafeException, KeyboardInterrupt):
        print("收到停止訊號，已停止自動操作。")
        return 130
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        print(f"程式停止：{error}", file=sys.stderr)
        return 2
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
