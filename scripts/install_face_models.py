#!/usr/bin/env python3
"""Download verified YuNet/SFace models without changing Python/ROS packages."""
import argparse
import hashlib
from pathlib import Path
import sys
import time
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"go2_jiaohu"))
from go2_ui.face_recognition.settings import FaceSettings, MODELS, ZOO_REVISION


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024*1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def install(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for filename, (family, checksum, size) in MODELS.items():
        target = destination/filename
        if target.is_file() and target.stat().st_size == size and digest(target) == checksum:
            print("已校验:", filename, flush=True)
            continue
        url = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO_REVISION}/models/{family}/{filename}"
        partial = target.with_suffix(".download")
        for attempt in range(3):
            try:
                print("正在下载:", filename, flush=True)
                with urlopen(url, timeout=60) as response, partial.open("wb") as output:
                    while chunk := response.read(1024*1024):
                        output.write(chunk)
                if partial.stat().st_size != size or digest(partial) != checksum:
                    raise ValueError("模型大小或 SHA-256 与官方 Git LFS 记录不一致")
                partial.replace(target)
                print("下载并校验完成:", filename, flush=True)
                break
            except Exception:
                partial.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(1)
    for family in {metadata[0] for metadata in MODELS.values()}:
        url = f"https://raw.githubusercontent.com/opencv/opencv_zoo/{ZOO_REVISION}/models/{family}/LICENSE"
        with urlopen(url, timeout=30) as response:
            (destination/f"{family}.LICENSE").write_bytes(response.read())
    print("人脸模型就绪:", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=FaceSettings.load().model_dir)
    install(parser.parse_args().model_dir)
