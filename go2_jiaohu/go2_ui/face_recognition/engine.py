"""CPU YuNet/SFace pipeline. It reads frames; it never owns a camera."""
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from .settings import FaceSettings, MODELS


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class GalleryEntry:
    name: str
    feature: np.ndarray
    photo: np.ndarray


@dataclass
class FaceMatch:
    box: tuple
    name: str | None
    similarity: float


@dataclass
class FaceResult:
    sequence: int
    captured_at: float
    frame: np.ndarray
    faces: list
    photo: np.ndarray | None
    selected_name: str | None
    elapsed: float


def read_photo(path):
    """imdecode supports Unicode paths on every deployment platform."""
    try:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    if image is not None and max(image.shape[:2]) > 1280:
        scale = 1280/max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def normalize(feature):
    vector = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or norm <= 1e-8:
        raise ValueError("无效的人脸特征")
    return vector/norm


def best_match(feature, gallery, threshold, margin):
    if not gallery:
        return None, 0.0
    # Multiple photos of one identity must not count as competing identities.
    candidates = {}
    for entry in gallery:
        score = float(np.clip(np.dot(feature, entry.feature), -1, 1))
        if entry.name not in candidates or score > candidates[entry.name][0]:
            candidates[entry.name] = (score, entry)
    ranked = sorted(candidates.values(), key=lambda item: item[0], reverse=True)
    score, entry = ranked[0]
    ambiguous = len(ranked) > 1 and score-ranked[1][0] < margin
    return (entry if score >= threshold and not ambiguous else None), score


def crop_face(frame, box):
    x, y, width, height = box
    pad = .18*max(width, height)
    left, top = max(0, int(x-pad)), max(0, int(y-pad))
    right = min(frame.shape[1], int(x+width+pad))
    bottom = min(frame.shape[0], int(y+height+pad))
    return frame[top:bottom, left:right].copy() if right > left and bottom > top else None


class FaceEngine:
    def __init__(self, settings: FaceSettings):
        self.settings = settings
        for filename in MODELS:
            path = settings.model_dir/filename
            if not path.is_file() or path.stat().st_size != MODELS[filename][2]:
                raise ValueError("人脸模型缺失或不完整，请运行 scripts/install_face_models.py")
        # The 2022 detector is intentionally pinned for system OpenCV 4.5.4.
        self.detector = cv2.FaceDetectorYN.create(
            str(settings.model_dir/"face_detection_yunet_2022mar.onnx"), "", (320, 320),
            settings.detection_threshold, .3, 2000,
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(settings.model_dir/"face_recognition_sface_2021dec.onnx"), "",
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
        self.gallery = []
        self.skipped = []

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, self.settings.max_side/max(height, width))
        image = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale)))) if scale < 1 else frame
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, rows = self.detector.detect(image)
        if rows is None:
            return []
        rows = rows.copy()
        rows[:, 0:14:2] *= width/image.shape[1]
        rows[:, 1:14:2] *= height/image.shape[0]
        valid = [row for row in rows if np.isfinite(row).all() and row[2] >= 12 and row[3] >= 12]
        return sorted(valid, key=lambda row: row[2]*row[3], reverse=True)

    def feature(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        return normalize(self.recognizer.feature(aligned))

    def load_gallery(self, cancelled=lambda: False):
        self.gallery, self.skipped = [], []
        root = self.settings.database_dir
        root.mkdir(parents=True, exist_ok=True)
        photos = sorted(path for path in root.rglob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.is_symlink())
        for path in photos:
            if cancelled():
                return
            relative = path.relative_to(root)
            name = relative.parts[0] if len(relative.parts) > 1 else path.stem
            image = read_photo(path)
            if image is None:
                self.skipped.append((path.name, "照片无法读取"))
                continue
            try:
                faces = self.detect(image)
                if len(faces) != 1:
                    self.skipped.append((path.name, "照片需包含且仅包含一张清晰人脸"))
                    continue
                self.gallery.append(GalleryEntry(name, self.feature(image, faces[0]), image))
            except (ValueError, cv2.error):
                self.skipped.append((path.name, "人脸特征提取失败"))

    def process(self, sequence, captured_at, frame):
        started = time.monotonic()
        faces, photos = [], []
        for row in self.detect(frame)[:self.settings.max_faces]:
            box = tuple(float(value) for value in row[:4])
            # A small distant face cannot provide reliable identity evidence.
            entry, score = (None, 0.0)
            if min(box[2:]) >= 32:
                feature = self.feature(frame, row)
                entry, score = best_match(feature, self.gallery, self.settings.similarity_threshold,
                                          self.settings.ambiguity_margin)
            faces.append(FaceMatch(box, entry.name if entry else None, score))
            photos.append(entry.photo if entry else crop_face(frame, box))
        # Show the largest unknown first; otherwise the largest known face.
        selected = next((index for index, face in enumerate(faces) if face.name is None), 0)
        return FaceResult(sequence, captured_at, frame, faces, photos[selected] if photos else None,
                          faces[selected].name if faces else None, time.monotonic()-started)
