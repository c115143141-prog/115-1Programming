"""讀取學生圖庫，每張圖寫一列正規化骨架，並產生 OJ 上傳檔。"""

import csv
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from query import NUM_LANDMARKS, get_pose

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "Data Set" / "Yoga-82-Pose-Search-Dataset" / "student" / "images"


def preprocess(folder):
    folder = Path(folder)
    images = sorted(folder.glob("*.jpg"))
    if not images:
        raise SystemExit(f"找不到 JPG 圖片，請確認資料夾：{folder}")

    # 與原始格式相同：filename, x0, y0, ..., x32, y32。
    columns = ["filename"]
    for index in range(NUM_LANDMARKS):
        columns.extend([f"x{index}", f"y{index}"])

    missing = 0
    output_csv = HERE / "features.csv"
    with open(output_csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for count, image in enumerate(images, 1):
            vector = get_pose(image)
            if len(vector) != NUM_LANDMARKS * 2:
                missing += 1
                vector = [""] * (NUM_LANDMARKS * 2)
            writer.writerow([image.name] + vector)
            if count % 250 == 0 or count == len(images):
                print(
                    f"{count}/{len(images)}，未偵測到人體 {missing} 張",
                    flush=True,
                )

    # 保持原本 OJ 封裝內容與名稱，不加入額外套件或檔案。
    with ZipFile(HERE / "submission.zip", "w", ZIP_DEFLATED) as package:
        package.write(HERE / "query.py", "query.py")
        package.write(output_csv, "features.csv")
    print(f"完成：{output_csv}、{HERE / 'submission.zip'}")


if __name__ == "__main__":
    preprocess(Path(sys.argv[1]) if len(sys.argv) > 1 else IMAGES)
