# DeepArm 三维 PushT 仿真

本演示使用项目的 DeepArm URDF，腕部加装一个固定圆头推杆。为保持原基准可复现，推杆场景使用原有刚性安装，不加载抓取场景的活动爪指。桌面、自由刚体 T 块、推杆与机械臂都由同一个 MuJoCo 场景计算；T 块在仿真推进过程中只因物理接触改变姿态。视频同时显示斜视角和俯视角。绿色轮廓只用于标记目标，不参与碰撞。

## 离线运行

在 DeepArm 根目录执行。物理仿真只用 CPU，无需窗口、相机、机械臂或模型服务。

```bash
uv run --python 3.12 --no-project --with 'mujoco==3.3.7' --with shapely python -m arm_control.pusht_mujoco --report /tmp/deeparm-pusht-3d.json
```

Linux 无桌面环境可以用 Xvfb 和 Mesa 软件渲染（系统需有 `xvfb-run`、`ffmpeg`）：

```bash
xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw uv run --python 3.12 --no-project --with 'mujoco==3.3.7' --with shapely --with opencv-python-headless python -m arm_control.pusht_mujoco --video /tmp/deeparm-pusht-3d.mp4 --report /tmp/deeparm-pusht-3d.json
```

`--single-push` 只执行第一次接触实验。默认运行完整的固定旋转场景；若退出后没有达到实际几何重叠率 99%，命令返回失败。

## 运动与验收

- 同一个 URDF 交叉核对 22 个姿态的正解；另用有限差分核对推杆自身的雅可比。机械臂的各轴关系见[运动学审查](kinematics-review.md)。
- 逆解用独立的推杆中心，约束空间位置和向下方向，不强制绕杆轴的转角。连续路点以上一解为初值，通过 `arm_control.kinematics.solve_dls` 共用数值迭代、检查残差和关节范围；实际运动只发关节执行器目标。监测非预期碰撞，包含桌面与连杆网格；固定底座和转动套环的装配接合对被明确排除。
- 7 次短推参数由该固定场景的三维物理试验预先选出，每一推之前均按新观测的 T 块位置、角度换算接触位置，推后抬起、等待静止再评分。正式推送后的覆盖率依次是 **85.59% → 91.86% → 94.52% → 97.55% → 98.08% → 98.56% → 99.14%**（初始 40.78%）。接触计数 876 是有接触的物理时间步，不是推送次数。

该结果仅证明这个固定三维场景可以完成。推杆安装、接触摩擦和控制增益仍是仿真设定，不能从中推断实机精度。PushT 场景独立运行；Open-RUA 默认也使用 MuJoCo，但其通用关节环境不含 T 块。

```bash
uv run --python 3.12 --no-project --with 'mujoco==3.3.7' --with shapely python -m unittest discover -s tests -p test_pusht_mujoco.py -v
```

## 五场景：同一套相机闭环规则

`arm_control.pusht_mujoco_rules` 独立于前文的固定动作演示。五组只指定起始与目标摆位，包含对角平移、双向旋转、远近转运及平移反转。每次推完撤到相机视线之外，重新从 RGB 轮廓估计物块位置和方向；规则依据 T 形边缘、接触方向和力臂挑选下一推。不使用逐场景动作表、MuJoCo 物块真值、仿真候选试推或学习模型。目标位姿由任务提供；仿真真值仅用于记录覆盖率和视觉误差。GIF 为实际物理过程的加速抽帧。

五组规则场景现在直接加载新版连杆夹爪。笔带平面夹持套，初始竖放在支座上；自由关节没有与腕部焊接。夹爪从张开状态闭合，经双侧物理接触夹住并提离支座，之后逐步检查双侧接触和笔尖相对腕部参考的最大偏移。仿真以笔尖相对腕部的测量值作工具坐标补偿，真机需要用可观测的工具标定/测量替换，不应直接沿用仿真数据。原固定推杆只用于上面的历史基准。

最新五组录像：[MP4](media/DeepArm-PushT-Gripped-Pen-Five-Scenes.mp4) · [GIF](media/DeepArm-PushT-Gripped-Pen-Five-Scenes.gif) · [逐推数据](media/DeepArm-PushT-Gripped-Pen-Five-Scenes.json)。44 次正式推送，五组实测重叠率均超过 99%；MP4 由同一段加速 GIF 转码。

```bash
xvfb-run -a env LP_NUM_THREADS=2 LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw OPENBLAS_NUM_THREADS=1 \
  uv run --python 3.12 --no-project --with 'mujoco==3.3.7' --with 'opencv-python<5' \
  --with shapely --with scipy --with pillow python -m arm_control.pusht_mujoco_rules \
  --max-pushes 20 --gif /tmp/DeepArm-PushT-Five-Scenes.gif --report /tmp/DeepArm-PushT-Five-Scenes.json
```

可复用的规则在 `arm_control/pusht_rules.py`，输入为标定相机估计的物块位姿、任务目标、T 块轮廓和工作空间参数，输出为接触与推程。迁移时应标定相机、桌面坐标和推杆，接入真机运动/接触反馈并重新检查遮挡、限位、速度与摩擦；尚未做真机验证，也不把空桌实验外推到任意物体或带障碍现场。
