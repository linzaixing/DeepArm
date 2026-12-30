# DeepArm 三维 PushT 仿真

本演示使用项目的五轴 DeepArm URDF 和原 STL 网格，腕部加装一个固定圆头推杆。桌面、自由刚体 T 块、推杆与机械臂都由同一个 MuJoCo 场景计算；T 块在仿真推进过程中只因物理接触改变姿态。视频同时显示斜视角和俯视角。绿色轮廓只用于标记目标，不参与碰撞。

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
