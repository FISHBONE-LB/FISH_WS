"""Face-only settings and pinned OpenCV Zoo model metadata."""
from dataclasses import dataclass
import os
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[2]
ZOO_REVISION = "91fb0290f50896f38a0ab1e558b74b16bc009428"
MODELS = {
    "face_detection_yunet_2022mar.onnx": (
        "face_detection_yunet", "50ef07f702a31741ca46a4c0d947773b64143b9362780237bf0d427d6c79bab7", 345478),
    "face_recognition_sface_2021dec.onnx": (
        "face_recognition_sface", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", 38696353),
}


@dataclass(frozen=True)
class FaceSettings:
    model_dir: Path = APP_ROOT/"models/face_recognition"
    database_dir: Path = APP_ROOT/"data/faces"
    similarity_threshold: float = .363
    ambiguity_margin: float = .05
    detection_threshold: float = .85
    max_side: int = 640
    max_faces: int = 6
    fps: float = 6.0

    @classmethod
    def load(cls):
        def folder(name, default):
            value = Path(os.environ.get(name) or default).expanduser()
            return value if value.is_absolute() else APP_ROOT/value
        try:
            threshold = float(os.environ.get("GO2_FACE_THRESHOLD", ".363"))
            fps = float(os.environ.get("GO2_FACE_FPS", "6"))
            if not 0 < threshold < 1 or not 1 <= fps <= 15:
                raise ValueError
        except ValueError:
            raise ValueError("人脸识别参数无效：匹配阈值应在 0–1 之间，帧率应在 1–15 之间") from None
        return cls(model_dir=folder("GO2_FACE_MODEL_DIR", cls.model_dir),
                   database_dir=folder("GO2_FACE_DATABASE", cls.database_dir),
                   similarity_threshold=threshold, fps=fps)
