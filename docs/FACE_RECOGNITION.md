# 巡检人脸识别

正式巡检的园区场景中，左侧视觉功能区提供“开启人脸识别”按钮，人脸画面位于中央。点击后复用现有 D435i 彩色帧，主彩色画面显示人脸检测框和姓名 / 陌生人标签；再次点击关闭，立即恢复原始彩色画面并清空卡片照片。

匹配到库内人员时，卡片显示对应登记照片和姓名；未匹配时，显示当前人脸的裁剪截图，标为“陌生人”。多人同时出现时主画面对所有处理到的人脸画框，卡片优先显示最大的陌生人；没有陌生人时显示最大的已知人脸。未检测到人脸或相机断流时清空照片，不保留旧识别结果。

## 使用本地人脸库

默认目录：`go2_jiaohu/data/faces/`。为每个人建一个姓名目录，加入清晰、单人的照片：

```text
go2_jiaohu/data/faces/
  张三/
    正面.jpg
    侧面.png
  李四/
    正面.jpg
```

也支持根目录中的 `张三.jpg`；支持 JPG、JPEG、PNG、BMP、WEBP，包括中文路径。每张照片必须检测到且只检测到一张人脸；不合格照片会跳过，并在界面事件区反馈。

加入或更换照片后，关闭再开启人脸识别，重新加载库。当前初始库为空，所有检测到的人脸先显示为“陌生人”。本地照片已被 Git 忽略，识别数据不上传；陌生人截图只在内存中显示，不自动保存或入库。

## 模型与运行方式

使用 [OpenCV 官方 YuNet / SFace 示例](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)的方案：YuNet 检测人脸及五个关键点，SFace 对齐、提取特征，再与库内照片做余弦相似度匹配。默认匹配阈值 0.363；不同身份的前两名得分相差小于 0.05 时按未匹配处理，同一人员的多张照片不作为竞争身份。

为兼容本机 OpenCV 4.5.4，固定使用 YuNet 2022mar 和 SFace 2021dec，不升级系统或虚拟环境的 OpenCV / NumPy，不改动全局 OpenCV 线程配置。模型和 SHA-256 固定到 OpenCV Zoo 提交 `91fb0290f50896f38a0ab1e558b74b16bc009428`。

本机已安装模型。迁移部署时运行：

```bash
/usr/bin/python3 scripts/install_face_models.py
```

安装脚本从 OpenCV 官方仓库下载约 39 MB 模型，校验大小与 SHA-256，并保存 YuNet 的 MIT 许可证及 SFace 的 Apache-2.0 许可证。运行识别时不联网，也不在按下按钮时临时下载模型。默认模型目录为 `go2_jiaohu/models/face_recognition/`。

可选环境变量（可放入本机原有 `.env`，修改后重启界面）：

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `GO2_FACE_DATABASE` | `data/faces` | 人脸库目录；相对路径以 `go2_jiaohu/` 为基准 |
| `GO2_FACE_MODEL_DIR` | `models/face_recognition` | 模型目录 |
| `GO2_FACE_THRESHOLD` | `0.363` | 余弦匹配阈值，越大越严格，需要按实际照片检验效果 |
| `GO2_FACE_FPS` | `6` | 推理频率上限，允许 1–15 |

模型在独立工作线程中按需加载，仅保留最新一帧待处理，检测最长边默认 640 像素，单帧最多处理六张人脸。检测框绘制在独立显示副本上，不修改相机缓存、深度或其他视觉功能的输入。照片与活体画面均可参与匹配；此功能未实现活体检测。

切换到交互页、其他巡检场景、建图导航，或开启人体跟随、点击停止 / 急停时，人脸识别随之关闭；既有动作继续沿用原控制链路。人体跟随占用相机时，人脸按钮提示先恢复彩色相机，不争抢相机。快速关闭再开启使用新的任务代次，旧结果不再回填。

独立导盲展示工作台保持原样，不启动此识别服务。布局预览仅显示禁用按钮，不加载人脸模型或连接设备。机械臂、设备检测及火点检测的待接入状态不变。目标跟踪另见 [巡检目标跟随说明](INSPECTION_TRACKING.md)，需要主动选人并锁定，不以人脸比对结果作为跟随条件。

## 验证和改动基线

修改前已在 `reports/face_recognition_baseline/20261209-150702/` 保存原有 2806 个受版本控制文件的 SHA-256、Git 状态及相关文件备份。只修改正式巡检适配层、该页预览入口、人脸库忽略规则和相关文档；相机采集、深度显示、ROS / 导航、语音、跟随、机械臂及导盲工作台源文件保持基线版本。

```bash
QT_QPA_PLATFORM=offscreen PYTHONNOUSERSITE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=go2_jiaohu:ros2_ws/src/go2_navigation \
/usr/bin/python3 -m pytest go2_jiaohu/tests/test_face_recognition.py \
  go2_jiaohu/tests/test_scene_ui.py go2_jiaohu/tests/test_workbench_ui.py \
  go2_jiaohu/tests/test_ui_entrypoints.py -q
```

测试覆盖真实 YuNet / SFace 的已知人匹配、不同人拒识、空库与无人脸；实际 UI 按钮、原彩色画面恢复、缓存不被修改、过期结果和断流清理；模型缺失提示、最新帧队列、快速开关与退出；以及与原停止、急停、跟随和导航入口的兼容。真实模型测试使用临时测试库，默认人脸库不加入测试人员资料。相机设备和真实人员照片需在现场检验。
