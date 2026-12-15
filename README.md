# Go2 Humble 一体化交互与导航工程

本仓库保存当前工程的源码、配置模板、测试和构建脚本。模型权重、虚拟环境、CUDA/PyTorch 运行库、编译产物、实机地图和历史测试数据不上传。
重新部署前请先阅读 [模型与本地环境说明](docs/LOCAL_RESOURCES.md)；已保留的第三方源码及其版本见 [第三方源码来源](docs/THIRD_PARTY.md)。

上一级“历史版本”中的源码副本已单独收录，见 [历史版本索引](history/README.md)。

本目录把原 `go2_jiaohu` 交互界面与 `yasuo` 导航工作空间迁移到：

- Ubuntu 22.04（Jammy，amd64 / arm64）
- ROS 2 Humble
- Python 3.10 + PyQt5
- Nav2 + SLAM Toolbox + CycloneDDS

常用 Qt 界面现为“交互 / 巡检”，默认打开巡检工作台，支持园区巡检、电厂巡检、森林防火三个场景。
在巡检页点击“建图与导航”展开原完整导航控制，保留选点、目标发送/取消、地图保存和急停等功能。
详见 [场景巡检界面说明](docs/SCENE_UI_PREVIEW.md)。

导航页、2.5D 导航、二维建图和已有地图定位默认使用 **Go2 本体雷达**。
实时 2.5D 地图和避障使用 `/utlidar/cloud` 与 `/utlidar/cloud_base`，
并用 `/utlidar/robot_odom` 对点云去畸变和提供导航位姿。
二维入口使用同一套点云去畸变和地面投影，由 SLAM Toolbox 或 AMCL 提供地图定位。
需要外接 HAP 时，构建使用 `bash scripts/build.sh --hap`，启动加 `lidar_source:=hap`。

Nav2 默认使用稳定转向控制器与
DWB，局部代价地图分辨率 4 cm、更新 20 Hz。LIO 全局代价地图分辨率 4 cm、更新 10 Hz。
LIO 全局路径重规划设为 5 Hz。室内提前给障碍留出绕行空间，相近的可通行路线优先延续。
LIO 在朝向不限、距目标 80 厘米内时优先检查原地对正和直线接近的完整路径。
空间不足时仍由格点规划器绕行。朝向不限时，直达受阻会换角度并提前 72 厘米对正，
原目标处的四个备用朝向均不可行后，接近点最多向来路偏移 5 厘米。两段路线都要通过碰撞检查，最终仍按原始目标验收。
完全受阻时原地等待，外层恢复最多重试 15 次。导航页会显示最近的受阻或中止原因。
进入目标点 0.10 m 范围即可完成，最终朝向不限。
桌面导航页的金色线显示控制器正在跟踪的剩余路径。切换目标、任务结束、定位失效或超过
0.75 秒没收到新路径时清空。原始规划结果仍可从 `/plan` 读取。
局部轨迹选择包含步态与近障碍速度约束，并根据双侧墙体和机身姿态处理窄道，
保留现有保护足迹及膨胀半径。传统二维建图、已有地图定位入口仍保留，
导航页可选室内与室外参数。

二维导航的底盘 TF 使用 Go2 腿部/IMU 状态估计。雷达逐点去畸变后生成水平扫描，
只把有实测回波支持的区域交给建图及避障。

命令行可直接选择地形配置：

```bash
ros2 launch go2_navigation go2_mapping.launch.py terrain_mode:=outdoor
ros2 launch go2_navigation go2_mapping.launch.py terrain_mode:=indoor
```

HAP 模式会自动启动驱动。若已在其他终端运行驱动，可加 `start_hap_driver:=false`。

使用教程与本地依赖见 [Go2_Humble_使用教程.md](Go2_Humble_使用教程.md) 和 [本地资源说明](docs/LOCAL_RESOURCES.md)。常用入口如下。

```bash
bash scripts/install_dependencies.sh
cp go2_jiaohu/.env.example go2_jiaohu/.env
bash scripts/build.sh
# 本体雷达 + 在线可通行地图 + Nav2
bash scripts/run_lio_navigation.sh
# 预览本体雷达地图，关闭底盘命令桥和自主导航
bash scripts/run_lio_navigation.sh enable_go2_base:=false enable_nav2:=false
# 二维建图与已有二维地图定位
bash scripts/run_mapping.sh
bash scripts/run_navigation.sh /绝对路径/地图.yaml
# 切回 HAP + FAST-LIO2，新开一个建图会话
bash scripts/run_lio_navigation.sh lidar_source:=hap
# 常用界面：交互 / 巡检；建图与导航按需展开
bash scripts/run_ui.sh
# 如需切回旧界面
bash scripts/run_ui.sh --legacy-ui
```

本机原始压缩包与历史工程副本未上传。请从 `.env.example` 创建不受 Git 跟踪的
`go2_jiaohu/.env`，配置本机 Ollama、Qwen ASR、Go2 网卡和报警接入。默认语音识别复用
上级 `yuyin/.venv-qwen` 和 `Qwen3-ASR-0.6B`，无需改动 ROS/UI 环境；
`GO2_ASR_BACKEND=whisper` 可切回旧识别器，详见 [交互说明](go2_jiaohu/README.md)。语音
对话与控制均在本地运行，不再需要云端 API 密钥。

语音/视觉动作默认通过 `unitree_sdk2_python` 的 `SportClient` 下发，并检查服务与 API
返回码；`GO2_MOTION_BACKEND=ros` 可切回 `go2_base` 兼容入口。SDK 直连模式下请勿同时
运行 Nav2 或其他底盘控制程序。

桌面默认 LIO 导航在空旷处的直行上限为 0.90 m/s，转向上限为 1.55 rad/s。
DWB 优先以 0.85 m/s 巡航，近障碍和到点时自动减速。参考建图半径为 6 m，
实时全局规划窗口为 10×10 m（目标需在当前窗口内），累计参考地图独立保留。
历史点云按变化分块更新，实时地面和障碍显示不等待整张参考地图重建。
本体雷达模式默认启用障碍记忆。单帧回波立即参与避障，跨帧确认后写入记忆。
已确认的障碍转到身后仍参与规划。3D 视图在 6 米内保留与记忆匹配的实测轮廓和高度颜色，
雷达证实障碍已移走后清除。关闭视图、定位失效或数据过期会重置临时显示缓存。
记忆只在本次定位会话内使用，清除需要实际观测证据。
本体雷达的历史建图先用同帧地面核对低回波，减少不同时刻地面高度偏差造成的黄色残点。
对平整地面上孤立的 10–13 厘米历史点，三个不同位置的观测需在 3 厘米内吻合。
保留相连结构、较高障碍旁的回波和地面证据不足的点。实时避障仍直接使用传感器数据。
跟踪路径时逐步提速，过滤直行时的小幅左右摆动。调整后的运动轨迹仍须通过碰撞检查。
本体雷达去畸变在独立任务中执行，保持里程计接收及时；空旷区域优先连续巡航，
同一目标的小幅路径更新不会强制把正在行走的机器狗切换为原地对正。

导航实现说明见 [LIO 导航包](ros2_ws/src/go2_lio_navigation/README.md)。
修改包可用 `bash scripts/build_navigation_fluency.sh` 构建，离线专项检查使用
`bash scripts/check_navigation_fluency.sh`，完整检查使用
`bash scripts/check_navigation_regressions.sh`。这些检查使用隔离 DDS 域和本机通信。
