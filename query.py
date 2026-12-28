"""以 MediaPipe Pose Landmarker Lite 擷取並比對 2D 人體姿勢。

CSV 維持 filename,x0,y0,...,x32,y32 格式；讀取查詢與圖庫時都會套用相同的
骨盆中心化及軀幹縮放，兼容原始圖庫的 MediaPipe 正規化座標。
"""

import csv
import os
from functools import lru_cache
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NUM_LANDMARKS = 33
VISIBILITY_MIN = 0.25
MAX_RESULTS = 35

# MediaPipe Pose 的左右對應索引。鏡像時先反轉 x，再交換左右關節。
_MIRROR_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
_MIRROR_INDEX = np.arange(NUM_LANDMARKS)
for _left, _right in _MIRROR_PAIRS:
    _MIRROR_INDEX[_left], _MIRROR_INDEX[_right] = _right, _left

# 關鍵姿勢關節給較高權重；臉部點權重低，以免頭部偵測偏差主導結果。
_POINT_WEIGHTS = np.full(NUM_LANDMARKS, 0.15, dtype=np.float64)
_POINT_WEIGHTS[11:17] = 1.2       # 肩、肘、腕
_POINT_WEIGHTS[23:33] = 1.0       # 髖、膝、踝、腳跟、腳尖
_POINT_WEIGHTS[[15, 16, 25, 26, 27, 28]] = 1.35
_BODY_INDICES = np.arange(11, 17).tolist() + np.arange(23, 33).tolist()
_UPPER_INDICES = set(range(11, 17))
_LOWER_INDICES = set(range(23, 33))

# 三點夾角：手肘、膝蓋、肩與髖。角度差以 180 度正規化。
_ANGLE_TRIPLETS = (
    (11, 13, 15, 1.15), (12, 14, 16, 1.15),  # 肘
    (23, 25, 27, 1.20), (24, 26, 28, 1.20),  # 膝
    (13, 11, 23, 0.80), (14, 12, 24, 0.80),  # 肩
    (11, 23, 25, 0.90), (12, 24, 26, 0.90),  # 髖
)


@lru_cache(maxsize=1)
def detector():
    """建立並重用單一 PoseLandmarker；OJ 可透過 POSE_MODEL 指定模型。"""
    model = Path(os.environ.get("POSE_MODEL", HERE / "pose_landmarker_lite.task"))
    if not model.exists():
        model = HERE.parent.parent / "pose_landmarker_lite.task"
    if not model.is_file():
        raise FileNotFoundError(
            "找不到 pose_landmarker_lite.task；請設定 POSE_MODEL 或放置模型檔。"
        )
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        num_poses=1,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _normalise_points(points):
    """在 CSV 與查詢端共用骨盆中心及軀幹縮放，避免座標系不一致。"""
    points = np.asarray(points, dtype=np.float64).reshape(NUM_LANDMARKS, 2).copy()
    valid = np.isfinite(points).all(axis=1)
    if int(valid.sum()) < 8:
        return None

    hip_ids = [index for index in (23, 24) if valid[index]]
    shoulder_ids = [index for index in (11, 12) if valid[index]]
    if hip_ids:
        center = np.mean(points[hip_ids], axis=0)
    elif shoulder_ids:
        center = np.mean(points[shoulder_ids], axis=0)
    else:
        center = np.mean(points[valid], axis=0)

    torso_lengths = [
        float(np.linalg.norm(points[shoulder] - points[hip]))
        for shoulder, hip in ((11, 23), (12, 24))
        if valid[shoulder] and valid[hip]
    ]
    if torso_lengths:
        scale = float(np.mean(torso_lengths))
    elif len(shoulder_ids) == 2 and len(hip_ids) == 2:
        scale = float(
            np.linalg.norm(np.mean(points[shoulder_ids], axis=0) -
                           np.mean(points[hip_ids], axis=0))
        )
    else:
        torso_ids = [index for index in (11, 12, 23, 24) if valid[index]]
        scale = float(np.median(np.linalg.norm(points[torso_ids] - center, axis=1))) \
            if torso_ids else 0.0

    # 低解析度或軀幹被遮擋時避免退化縮放；此下限在 CSV 與查詢端完全相同。
    scale = max(scale, 0.01)
    points[valid] = (points[valid] - center) / scale
    return points


def _landmarks_to_features(landmarks, width, height):
    """將 MediaPipe 33 點轉為正規化 2D 骨架；低可見度點以 NaN 標示。"""
    points = np.full((NUM_LANDMARKS, 2), np.nan, dtype=np.float64)
    visibility = np.zeros(NUM_LANDMARKS, dtype=np.float64)
    for index, point in enumerate(landmarks[:NUM_LANDMARKS]):
        visibility[index] = float(getattr(point, "visibility", 1.0) or 0.0)
        if visibility[index] >= VISIBILITY_MIN:
            # 舊版圖庫 CSV 儲存的是 MediaPipe 原生正規化 x/y，因此查詢端也用同一座標系。
            points[index] = (float(point.x), float(point.y))
    return _normalise_points(points)


def get_pose(image_path):
    """取得 CSV 可直接寫入的 66 個值；沒有可靠人體時回傳空清單。"""
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    result = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return []

    points = _landmarks_to_features(result.pose_landmarks[0], width, height)
    if points is None:
        return []

    # 仍維持 x0,y0,...,x32,y32 欄位與順序；低可見度單點以空欄保存。
    vector = []
    for x, y in points:
        if np.isfinite(x) and np.isfinite(y):
            vector.extend([float(x), float(y)])
        else:
            vector.extend(["", ""])
    return vector


def _parse_row(row):
    """讀取一列 CSV；空欄或非有限數值視為不可用關節。"""
    values = np.full((NUM_LANDMARKS, 2), np.nan, dtype=np.float64)
    for index in range(NUM_LANDMARKS):
        start = 1 + 2 * index
        if len(row) <= start + 1:
            continue
        try:
            x, y = row[start], row[start + 1]
            if x.strip() and y.strip():
                pair = (float(x), float(y))
                if np.isfinite(pair).all():
                    values[index] = pair
        except (TypeError, ValueError):
            continue
    return values


@lru_cache(maxsize=2)
def load_features(feature_path):
    """載入圖庫骨架；不含人體或格式錯誤的列會略過。"""
    names, vectors = [], []
    path = Path(feature_path).resolve()
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows, None)
        for row in rows:
            if not row or not row[0].strip():
                continue
            points = _parse_row(row)
            if int(np.isfinite(points).all(axis=1).sum()) < 8:
                continue
            points = _normalise_points(points)
            if points is None:
                continue
            names.append(row[0])
            vectors.append(points)
    if not vectors:
        return [], np.empty((0, NUM_LANDMARKS, 2), dtype=np.float64)
    return names, np.stack(vectors)


def _angles(points):
    values = np.full(len(_ANGLE_TRIPLETS), np.nan, dtype=np.float64)
    for index, (first, middle, last, _weight) in enumerate(_ANGLE_TRIPLETS):
        triple = points[[first, middle, last]]
        if not np.isfinite(triple).all():
            continue
        a = triple[0] - triple[1]
        b = triple[2] - triple[1]
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator < 1e-8:
            continue
        cosine = float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))
        values[index] = float(np.arccos(cosine) / np.pi)
    return values


def _pose_distance(query_points, gallery_points):
    """回傳坐標與夾角合成距離，以及共同可用的姿勢資訊比例。"""
    q_valid = np.isfinite(query_points).all(axis=1)
    g_valid = np.isfinite(gallery_points).all(axis=1)
    overlap = q_valid & g_valid
    upper_overlap = sum(bool(overlap[index]) for index in _UPPER_INDICES)
    lower_overlap = sum(bool(overlap[index]) for index in _LOWER_INDICES)
    if upper_overlap < 2 or lower_overlap < 2:
        return float("inf"), 0.0

    point_weights = _POINT_WEIGHTS[overlap]
    point_delta = query_points[overlap] - gallery_points[overlap]
    point_errors = np.minimum(np.linalg.norm(point_delta, axis=1) / 1.5, 1.0)
    coordinate_score = float(np.average(point_errors, weights=point_weights))

    query_angles = _angles(query_points)
    gallery_angles = _angles(gallery_points)
    angle_valid = np.isfinite(query_angles) & np.isfinite(gallery_angles)
    if angle_valid.any():
        angle_weights = np.asarray(
            [item[3] for item in _ANGLE_TRIPLETS], dtype=np.float64
        )[angle_valid]
        angle_errors = np.abs(query_angles[angle_valid] - gallery_angles[angle_valid])
        angle_score = float(np.average(angle_errors, weights=angle_weights))
        score = 0.62 * coordinate_score + 0.38 * angle_score
    else:
        score = coordinate_score

    query_coverage = float(np.mean(q_valid[_BODY_INDICES]))
    gallery_coverage = float(np.mean(g_valid[_BODY_INDICES]))
    coverage = min(query_coverage, gallery_coverage)
    return score, coverage


def _mirror(points):
    """水平鏡像並交換左右點，回傳新的骨架陣列。"""
    mirrored = points[_MIRROR_INDEX].copy()
    mirrored[:, 0] *= -1.0
    return mirrored


def _mirror_batch(points):
    mirrored = points[:, _MIRROR_INDEX, :].copy()
    mirrored[:, :, 0] *= -1.0
    return mirrored


def _angles_batch(points):
    """一次計算圖庫中多個骨架的關節內角，回傳 [張數, 角度特徵數]。"""
    result = np.full((len(points), len(_ANGLE_TRIPLETS)), np.nan, dtype=np.float64)
    for index, (first, middle, last, _weight) in enumerate(_ANGLE_TRIPLETS):
        triple = points[:, [first, middle, last], :]
        valid = np.isfinite(triple).all(axis=(1, 2))
        if not valid.any():
            continue
        a = triple[:, 0] - triple[:, 1]
        b = triple[:, 2] - triple[:, 1]
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid &= denominator > 1e-8
        cosine = np.zeros(len(points), dtype=np.float64)
        cosine[valid] = np.sum(a[valid] * b[valid], axis=1) / denominator[valid]
        result[valid, index] = np.arccos(np.clip(cosine[valid], -1.0, 1.0)) / np.pi
    return result


def _pose_distances_batch(query_points, gallery_points):
    """向量化計算一個查詢骨架對圖庫的座標／角度距離與可用率。"""
    query_valid = np.isfinite(query_points).all(axis=1)
    gallery_valid = np.isfinite(gallery_points).all(axis=2)
    overlap = gallery_valid & query_valid[None, :]
    upper_count = overlap[:, 11:17].sum(axis=1)
    lower_count = overlap[:, 23:33].sum(axis=1)

    weights = _POINT_WEIGHTS[None, :] * overlap
    denominator = weights.sum(axis=1)
    delta = np.where(
        overlap[:, :, None], gallery_points - query_points[None, :, :], 0.0
    )
    errors = np.minimum(np.linalg.norm(delta, axis=2) / 1.5, 1.0)
    coordinate_score = np.divide(
        (errors * weights).sum(axis=1), denominator,
        out=np.full(len(gallery_points), np.inf, dtype=np.float64),
        where=denominator > 0.1,
    )

    query_angles = _angles(query_points)
    gallery_angles = _angles_batch(gallery_points)
    angle_valid = np.isfinite(gallery_angles) & np.isfinite(query_angles)[None, :]
    angle_weights = np.asarray([item[3] for item in _ANGLE_TRIPLETS], dtype=np.float64)
    weighted_angles = angle_valid * angle_weights[None, :]
    angle_denominator = weighted_angles.sum(axis=1)
    angle_errors = np.where(
        angle_valid,
        np.abs(gallery_angles - query_angles[None, :]),
        0.0,
    )
    angle_score = np.divide(
        (angle_errors * weighted_angles).sum(axis=1), angle_denominator,
        out=np.zeros(len(gallery_points), dtype=np.float64),
        where=angle_denominator > 0.1,
    )

    score = 0.62 * coordinate_score + 0.38 * angle_score
    score[angle_denominator <= 0.1] = coordinate_score[angle_denominator <= 0.1]
    score[(upper_count < 2) | (lower_count < 2)] = np.inf

    query_coverage = float(np.mean(query_valid[_BODY_INDICES]))
    gallery_coverage = np.mean(gallery_valid[:, _BODY_INDICES], axis=1)
    coverage = np.minimum(query_coverage, gallery_coverage)
    return score, coverage


def query(image_path, feature_path):
    """輸入查詢圖片路徑，回傳最多 45 個相似圖庫檔名；不相似則回傳 []。"""
    target_vector = get_pose(image_path)
    if not target_vector:
        return []
    target = np.asarray(
        [np.nan if value == "" else float(value) for value in target_vector],
        dtype=np.float64,
    ).reshape(NUM_LANDMARKS, 2)

    names, vectors = load_features(str(Path(feature_path).resolve()))
    if not names:
        return []

    direct_distances, direct_coverages = _pose_distances_batch(target, vectors)
    mirror_distances, mirror_coverages = _pose_distances_batch(
        target, _mirror_batch(vectors)
    )
    use_mirror = mirror_distances < direct_distances
    distances = np.minimum(direct_distances, mirror_distances)
    coverages = np.where(use_mirror, mirror_coverages, direct_coverages)

    finite = np.isfinite(distances)
    if not finite.any():
        return []
    order = np.argsort(distances, kind="stable")
    nearest_count = min(15, int(finite.sum()))
    neighborhood = distances[order[:nearest_count]]

    # 無標籤的開集合拒答門檻：依最近鄰群的距離分布調整，並對低可見度查詢收緊。
    # 數值是啟發式初始值，應以允許使用的驗證查詢調整，而非標籤硬編碼。
    median_neighbor = float(np.median(neighborhood))
    threshold = float(np.clip(0.72 * median_neighbor + 0.10, 0.38, 0.55))
    best_coverage = float(coverages[order[0]])
    threshold *= 0.85 + 0.15 * best_coverage
    if distances[order[0]] > threshold:
        return []

    nearest = [int(index) for index in order[:MAX_RESULTS] if np.isfinite(distances[index])]
    return [names[index] for index in nearest]


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        raise SystemExit("用法：python query.py <查詢圖片路徑> [features.csv 路徑]")
    csv_path = Path(sys.argv[2]) if len(sys.argv) == 3 else HERE / "features.csv"
    print(query(sys.argv[1], csv_path))
