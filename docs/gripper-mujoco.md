# DeepArm 双指夹爪抓取仿真

保留原 A3 末端的安装位置、导轨和爪指轮廓。融合的 `jaw.stl` 沿原装配面拆成固定导轨和两片爪指。ID6 电机只在旋转轴上施加扭矩；两根连杆分别铰接到曲柄两端和滑块销，带动爪指沿原导轨平移。MuJoCo 求解这两条闭合运动链，两个滑块没有独立驱动，也不再假定固定传动比。仿真选用约 29.5 mm 曲柄半径、59 mm 连杆，每指行程约 46.4 mm，空载接触间隙约 **4–97 mm**。腕部接口、`tool_tcp` 和原爪尖中心 `gripper_tip` 保留；连杆尺寸是仿真建模值，原融合网格不能提供内部实测数据。

## 离线复跑

在仓库根目录执行，无需机械臂、相机或图形界面：

```bash
uv run --python 3.12 --no-project --with 'mujoco>=3.3.7,<3.4' --with 'mcp==1.30.0' python -m arm_control.grasp_mujoco
```

默认场景夹起物块，走高位弧线、协同转腕、下降到地面垃圾桶上方、松爪落桶，再抬臂撤离。每段动作通过本地 MCP 会话调用现有的 `joint_command`，夹持反馈用 `joint_status`。共用[底层运动会话](motion-core-design.md)生成受限参考并核对臂轴停稳，场景只提供动作目标、超时预算和接触/落桶判定。`--pick-only` 可复跑不含垃圾桶的短演示。

旧录制直接设置目标，抬升速度过渡不平滑、臂轴阻尼偏低；约 **20 mm** 的抬升回摆在没有 MCP 时即可复现。现在限制加速度、提高该演示的臂轴阻尼，并调硬夹持面的仿真接触以免转腕时碰撞层压入过深。用 **55 g** 自由物块复验：初段抬升约 **66 mm**，超调约 **2.4 mm**，落桶前最后 0.25 秒爪尖位移 **1.25 mm**。按 ID1–ID5 实测角度跨度为 **89°、67°、33°、69°、41°**。搬运中未丢失双侧夹持，机械臂未撞桶；撤离后物块仍在桶底。网页视觉对准仍使用合成图像，此处独立验证接触抓取。

可选保存五张动作阶段图。Linux 下可用 Xvfb 和 Mesa 软件渲染：

```bash
xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw \
  uv run --python 3.12 --no-project --with 'mujoco>=3.3.7,<3.4' \
  --with 'mcp==1.30.0' --with pillow python -m arm_control.grasp_mujoco --snapshots /tmp/deeparm-grasp
```

如需重新拆分原始 STL，可运行 `uv run --python 3.12 --no-project --with trimesh --with scipy --with networkx --with mapbox-earcut --with shapely --with rtree python tools/split_original_gripper.py`。

尺寸、摩擦和夹持力是仿真设定；这组数据不代表真机的负载能力或抓取成功率。
