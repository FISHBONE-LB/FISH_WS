"""Interaction/inspection UI: --preview never imports device controllers."""
import argparse
import os
from pathlib import Path
import sys

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel

from go2_ui.scene_preview.scene_page import ScenePage, Card


def make_preview_window():
    window = QMainWindow()
    window.setWindowTitle("邦邦 · 场景巡检 UI 独立预览（无设备连接）")
    page = ScenePage(preview=True)
    window.setCentralWidget(page)
    window.scene_page = page
    page.scene_requested.connect(page.set_scene)
    page.navigation_requested.connect(page.show_navigation)
    placeholder = Card("完整建图与导航", "布局预览")
    info = QLabel("实机模式将嵌入现有完整导航页面\n\n"
                  "保留 RViz 选点、目标坐标、开始 / 取消导航、地图保存、运行日志与急停。\n\n"
                  "当前为无设备预览，不启动 ROS、相机、导航或底盘控制。\n\n"
                  "点击上方「收起建图与导航」返回场景监控。")
    info.setAlignment(Qt.AlignCenter)
    info.setWordWrap(True)
    placeholder.box.addWidget(info, 1)
    page.navigation_layout.addWidget(placeholder)
    page.action_requested.connect(lambda action: page.add_event({
        "read": "预览模式：未连接相机与视觉模型，暂无识别结果。",
        "follow_preview": "预览模式：人体跟随未连接；实机模式可打开预览后主动开始跟随。",
        "stop": "预览模式：当前没有运行中的功能。",
        "emergency": "预览模式：没有连接控制通道，未发送实机急停。",
    }.get(action, "预览模式：未执行实机操作。")))
    return window


def main():
    parser = argparse.ArgumentParser(description="邦邦交互与巡检界面（常用 UI）")
    parser.add_argument("--preview", action="store_true", help="仅查看布局，不连接任何设备")
    parser.add_argument("--scene", choices=("campus", "power", "forest"), default="campus")
    start_page = parser.add_mutually_exclusive_group()
    start_page.add_argument("--interaction", action="store_true", help="实机模式从交互页打开")
    start_page.add_argument("--navigation", action="store_true", help="启动后展开完整建图与导航，兼容原启动参数")
    parser.add_argument("--screenshot", help="仅预览模式：保存截图并退出")
    parser.add_argument("--size", default="1440x900", help="截图/预览尺寸，例如 1440x900")
    args = parser.parse_args()
    if args.screenshot and not args.preview:
        parser.error("--screenshot 仅支持 --preview")
    try:
        width, height = map(int, args.size.lower().split("x"))
        if width < 640 or height < 480:
            raise ValueError
    except ValueError:
        parser.error("--size 请使用至少 640x480 的 宽x高")
    if not args.preview and os.environ.get("GO2_MAP_ONLINE", "1").lower() not in ("0", "false", "no", "off"):
        # Ubuntu's PyQtWebEngine binding must be imported before QApplication.
        # Map requests still start lazily when the map widget becomes visible.
        from go2_ui.maps.widget import webengine_types
        try:
            webengine_types()
        except ImportError:
            pass  # The map card will show a usable installation hint.
    app = QApplication([sys.argv[0]])
    app.setApplicationName("邦邦交互与巡检平台")
    if args.preview:
        window = make_preview_window()
    else:
        os.environ["GO2_DEPLOY_MODE"] = "1"
        from go2_ui.runtime_logging import configure_logging
        configure_logging()
        from go2_ui.scene_preview.dashboard import SceneDashboard
        qss = Path(__file__).parent / "go2_ui/resources/qss/cyber_blue.qss"
        app.setStyleSheet(qss.read_text(encoding="utf-8"))
        window = SceneDashboard()
        if not args.interaction:
            window.switch_page(1)
    if window.scene_page.scene != args.scene:
        window.scene_page.set_scene(args.scene)
    if args.navigation and not args.preview:
        window._toggle_navigation(True)
    window.resize(width, height)
    if args.screenshot:
        window.show()
        def capture():
            path = Path(args.screenshot).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(path)):
                print(f"截图保存失败：{path}", file=sys.stderr)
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
