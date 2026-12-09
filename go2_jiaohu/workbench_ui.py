"""Standalone workbench entry; no changes to main.py or the common UI."""
import argparse
import os
from pathlib import Path
import sys

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QLabel

from go2_ui.scene_preview.scene_page import Card
from go2_ui.ui.top_bar import TopBar
from go2_ui.ui.widgets.cyber_background import CyberBackground
from go2_ui.workbench.page import WorkbenchPage, remove_school_brand, GUIDE_TITLE


def make_preview_window():
    window = QMainWindow()
    window.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
    window.setWindowTitle(f"{GUIDE_TITLE} · 预览（无设备连接）")
    central = CyberBackground()
    window.setCentralWidget(central)
    root = QVBoxLayout(central)
    root.setContentsMargins(10, 10, 10, 10)
    root.setSpacing(10)
    window.top_bar = TopBar()
    remove_school_brand(window.top_bar)
    window.top_bar.title.setText(GUIDE_TITLE)
    root.addWidget(window.top_bar)
    page = WorkbenchPage(preview=True)
    root.addWidget(page, 1)
    window.scene_page = page
    page.navigation_requested.connect(page.show_navigation)
    card = Card("完整建图与导航", "布局预览")
    text = QLabel("实机模式保留完整的选点、目标取消、地图保存与急停。\n\n当前预览不连接设备。")
    text.setWordWrap(True)
    text.setAlignment(Qt.AlignCenter)
    card.box.addWidget(text, 1)
    page.navigation_layout.addWidget(card)

    def preview_action(action):
        if action in ("voice_start", "voice_stop"):
            page.voice_status.setText("预览模式 · 未连接麦克风")
            page.voice_message("提示", "预览模式没有启动录音或语音模型。")
        page.add_event("预览模式：未执行实机操作。")
    page.action_requested.connect(preview_action)
    return window


def main():
    parser = argparse.ArgumentParser(description="邦邦智能导盲助手工作台；保留原常用 UI")
    parser.add_argument("--preview", action="store_true", help="只看布局，不连接设备")
    parser.add_argument("--screenshot", help="仅预览模式：保存截图并退出")
    parser.add_argument("--size", default="1280x800")
    args = parser.parse_args()
    if args.screenshot and not args.preview:
        parser.error("--screenshot 仅支持 --preview")
    try:
        width, height = map(int, args.size.lower().split("x"))
        if width < 640 or height < 480:
            raise ValueError
    except ValueError:
        parser.error("--size 请使用至少 640x480 的 宽x高")
    app = QApplication([sys.argv[0]])
    app.setApplicationName(GUIDE_TITLE)
    stylesheet = Path(__file__).parent/"go2_ui/resources/qss/cyber_blue.qss"
    app.setStyleSheet(stylesheet.read_text(encoding="utf-8"))
    if args.preview:
        window = make_preview_window()
    else:
        os.environ["GO2_DEPLOY_MODE"] = "1"
        from go2_ui.runtime_logging import configure_logging
        configure_logging()
        from go2_ui.workbench.dashboard import WorkbenchDashboard
        window = WorkbenchDashboard()
    window.resize(width, height)
    if args.screenshot:
        window.show()
        def capture():
            path = Path(args.screenshot).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(path)):
                app.exit(1)
                return
            print(path)
            app.quit()
        QTimer.singleShot(250, capture)
    else:
        window.showMaximized()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
