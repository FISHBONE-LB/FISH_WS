"""Draw Chinese labels on a private display copy, preserving camera buffers."""
from dataclasses import dataclass

from PyQt5.QtCore import Qt, QRect
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen


def to_image(frame):
    if frame is None:
        return None
    height, width = frame.shape[:2]
    return QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888).copy()


@dataclass
class FaceDisplay:
    captured_at: float
    frame: QImage
    photo: QImage | None
    label: str
    summary: str
    badge: str


def present(result):
    frame = to_image(result.frame)
    painter = QPainter(frame)
    font = QFont("Noto Sans CJK SC")
    font.setPixelSize(max(14, min(24, frame.width()//40)))
    painter.setFont(font)
    for face in result.faces:
        x, y, width, height = map(round, face.box)
        color = QColor("#46d6b3" if face.name else "#ff9e68")
        box = QRect(x, y, width, height).intersected(frame.rect().adjusted(0, 0, -1, -1))
        if box.isEmpty():
            continue
        painter.setPen(QPen(color, max(2, frame.width()//320)))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(box)
        text = face.name if face.name else "陌生人"
        text = painter.fontMetrics().elidedText(text, Qt.ElideRight, max(20, frame.width()-box.left()-12))
        text_width = painter.fontMetrics().horizontalAdvance(text)+10
        text_height = painter.fontMetrics().height()+6
        top = max(0, box.top()-text_height)
        label = QRect(box.left(), top, text_width, text_height)
        painter.fillRect(label, QColor("#0c1522"))
        painter.setPen(color)
        painter.drawText(label.adjusted(5, 0, -3, 0), Qt.AlignVCenter, text)
    painter.end()
    if not result.faces:
        return FaceDisplay(result.captured_at, frame, None, "未检测到人脸", "未检测到人脸", "识别中")
    unknown = sum(face.name is None for face in result.faces)
    names = list(dict.fromkeys(face.name or "陌生人" for face in result.faces))
    label = result.selected_name or "陌生人"
    summary = "、".join(names)+f" · {len(result.faces)} 人"
    if len(result.faces) > 1 and unknown:
        label += f" · 陌生人 {unknown} 人"
    return FaceDisplay(result.captured_at, frame, to_image(result.photo), label, summary,
                       "已识别" if result.selected_name else "陌生人")
