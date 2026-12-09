# 场景巡检 UI 使用说明

此版本已设为常用界面，`scripts/run_ui.sh` 与 `go2_jiaohu/main.py` 默认启动“交互 / 巡检”工作台。
正式使用以此巡检界面为准；独立导盲工作台仅保留作展示和录屏，不替换默认入口。
原界面入口保存在 `go2_jiaohu/legacy_ui.py`，可通过 `bash scripts/run_ui.sh --legacy-ui` 切回。
原独立启动脚本 `scripts/run_scene_ui.sh` 作为兼容入口保留，与常用入口共用同一启动流程和进程锁。

## 先看布局（不连接设备）

在工作区根目录运行：

```bash
bash scripts/run_ui.sh --preview
```

点击顶部按钮切换园区巡检、电厂巡检和森林防火。预览入口只依赖系统 PyQt5，不加载 ROS、相机、模型和运动控制器，可与原界面同时打开。

```bash
# 直接查看电厂或森林场景
bash scripts/run_ui.sh --preview --scene power
bash scripts/run_ui.sh --preview --scene forest

# 无桌面时生成截图
QT_QPA_PLATFORM=offscreen bash scripts/run_ui.sh --preview \
  --scene campus --screenshot reports/scene_ui_preview/campus.png
```

## 接入现有功能

先退出正在运行的 UI，避免两套程序占用同一相机。新旧实机入口共用同一进程锁。

```bash
QT_QPA_PLATFORM=xcb bash scripts/run_ui.sh
# 如需首先打开原来的交互页
QT_QPA_PLATFORM=xcb bash scripts/run_ui.sh --interaction
# 直接展开建图与导航（兼容旧启动参数）
QT_QPA_PLATFORM=xcb bash scripts/run_ui.sh --navigation
# 切回旧版界面
QT_QPA_PLATFORM=xcb bash scripts/run_ui.sh --legacy-ui
```

实机入口默认打开场景页，底部入口为“交互 / 巡检”。“交互”沿用原首页的控件、布局和控制链路。
本机桌面的“邦邦巡检平台”入口调用 `scripts/run_ui_desktop.sh`，再由原 `scripts/run_ui.sh` 加载部署环境并启动默认巡检页，保留同一进程锁。无需打开终端；启动输出追加到 `reports/ui/desktop-launch.log`，启动失败时显示桌面通知。桌面入口模板位于 `scripts/desktop/bangbang-inspection.desktop`，迁移机器时需更新其中的绝对路径。
巡检页采用大幅彩色主画面搭配右侧辅助画面网格，彩色画面按原始比例放大，保留完整视野，支持高分屏缩放。
左侧主画面与中间辅助网格采用稳定的 5:4 空间比例，图像始终等比显示，允许适量留白。
视频帧刷新只更新画面，不按帧重算列宽、行高或卡片最小尺寸；调整窗口和切换场景时才更新布局。
右侧地图与检测栏宽度控制在 250–340 像素，通常约占页面五分之一到四分之一；卫星地图约占右栏高度的三成，其余用于检测反馈。
窗口高度不足时自动压缩装饰、间距和说明文字，为画面及控制按钮留出空间；识别结果与日志可在各自面板内滚动。

| 功能 | 当前行为 |
| --- | --- |
| 彩色 / 深度画面 | 复用原 D435i 单实例采集；没有新帧时显示等待，不用 Go2 相机代替 |
| 读取当前画面 | 调用原视觉感知控制器，右下显示识别结果、错误与日志 |
| 园区人体跟随 | 接入现有广角红外人体跟随，先预览，再主动开始；沿用 0.35 m/s、1.5 m 默认值 |
| 人脸识别 / 陌生人跟踪 | 独立画面及状态占位，标记待接入；不把人体跟随当成身份识别 |
| 电厂画面读取 | 使用现有通用视觉模型；专用仪表识别未实现 |
| 机械臂控制 | 三个场景均预留作业画面、控制入口和状态位置，待接入 |
| 火点检测 / 火源报警 | 预留检测画面、报警和反馈状态，待接入；未模拟安全结论 |
| 右上卫星地图 | 高德真实卫星影像与道路标注；支持园区参考位置、拖动缩放、双击设参考点，不用于 SLAM 或导航目标 |
| 建图与导航 | 默认隐藏，点击顶部按钮才创建并激活原完整 NavigationPage |
| 收起导航 | 只隐藏显示，不取消目标、不退出导航；导航占用控制权时不能启动人体跟随 |
| 急停 | 实机模式停止当前交互任务，并向原 ROS 导航桥提交 emergency_stop；反馈来自原控制链路 |

切换场景会先停止视觉 / 跟随功能。人体跟随异步退出时，本次切换会保留原场景，待相机释放后再点击切换。
切换场景和收起导航均不会取消正在执行的导航任务；需要停车时使用急停、取消目标或关闭导航。
相机被人体跟随独占时，主画面明确标为广角红外，彩色画面在退出跟随后恢复。

“交互”页的深度信息显示提供 0–4 / 0–6 / 0–10 米色标范围（默认 6 米）、距离色条、有效深度比例及显示降噪开关。
红色表示接近或超过当前色标上限，暗色表示无有效测距；有效深度偏少时会提示，中心无回波时显示“无有效测距”。
显示降噪仅平滑有效区域内的小幅变化，不填补空洞，不修改原始深度、RGB-D 对齐和导航输入。
巡检页复用相同深度画面，深度卡片显示有效比例，悬停可查看完整测距状态。

## 高德卫星地图

正式巡检页右上已接入高德卫星影像，三个巡检场景共用地图。当前本机默认显示西安电子科技大学北校区附近，保留位置标记，仅供室内演示时参考，不代表机器人实时位置。支持拖动、缩放、双击设置参考点，以及点击 ⌖ 回到初始位置；所有操作均不向建图或导航发送坐标。

高德 Logo 与 SDK 版权标识缩到原始大小的 20%，共用黑色窄底栏，避免叠在卫星影像上；保留原有标识节点及链接。

密钥读取自本机 `go2_jiaohu/.env.amap`（Git 忽略，权限 600）。安全密钥由绑定到 `127.0.0.1` 的本地代理追加，不注入地图 HTML，地图请求 URL 不写日志。环境变量可覆盖文件配置，空的 Key 模板不覆盖本机密钥。

复制到其他机器时，在目标机器单独配置 Web 端 JS API Key 及其配套安全密钥：

```dotenv
AMAP_JS_KEY=填写目标机器使用的Key
AMAP_SECURITY_CODE=填写配套安全密钥
AMAP_CENTER=108.9189,34.2338
AMAP_ZOOM=16
AMAP_LOCATION_LABEL=西安电子科技大学北校区
```

固定参考点使用高德 GCJ-02 经度、纬度。删除 `AMAP_CENTER` 或设为空时，尝试 IP 城市级大致定位；定位失败仍可拖动地图或双击设置参考点。固定参考点不会申请设备精确定位权限。断网、Key 无效或加载超时时卡片提示错误并提供重试，相机及其他面板继续使用。

地图依赖系统 `python3-pyqt5.qtwebengine`（已加入 `scripts/install_dependencies.sh`）。本机系统已有 Qt 原生库，Python 绑定暂放在被 Git 忽略的 `third_party/qtwebengine_python`，无需改动全局 Python；迁移机器时通过依赖安装脚本安装标准包。WebEngine 在 QApplication 创建前导入，地图实际请求仅在卡片可见时启动。

`--preview` 始终使用离线占位，不加载浏览器引擎或访问高德。`GO2_MAP_ONLINE=0` 可禁用正式界面的地图联网。独立导盲工作台继续保留语音输入区，不启用卫星地图。

接口依据：[高德 JS API 安全密钥配置](https://lbs.amap.com/api/javascript-api-v2/guide/abc/jscode)、[卫星图示例](https://developer.amap.com/demo/javascript-api-v2/example/layers/satellite)。

## 文件和验证

- `go2_jiaohu/main.py`：常用启动入口，默认场景 UI，`--legacy-ui` 选择旧版。
- `go2_jiaohu/scene_ui.py`：场景 UI 启动逻辑，提供无设备预览和截图。
- `go2_jiaohu/legacy_ui.py`：保留的原版启动器。
- `go2_jiaohu/go2_ui/scene_preview/scene_page.py`：布局、场景配置和显示组件。
- `go2_jiaohu/go2_ui/scene_preview/dashboard.py`：复用原首页和既有控制器的适配层。
- `go2_jiaohu/tests/test_scene_ui.py`：无设备场景切换、导航生命周期、急停路由、画面失效与小屏布局验证。

```bash
QT_QPA_PLATFORM=offscreen \
PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=go2_jiaohu:ros2_ws/src/go2_navigation \
/usr/bin/python3 -m pytest go2_jiaohu/tests/test_scene_ui.py -q
```

离线验证不启动实机导航，不下发机器人运动。相机、模型、RViz 嵌入和实机响应需在设备环境中验收。
