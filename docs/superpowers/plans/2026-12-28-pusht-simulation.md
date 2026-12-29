# PushT CPU Simulation Implementation Plan

**Goal:** 在无 GPU、相机、机械臂的机器上，用官方 PushT 物理仿真完成单臂推块闭环。

**Architecture:** `arm_control/pusht_agent.py` 根据新观测决定继续、换边或停止；`arm_control/pusht_sim.py` 实现官方环境接入、CPU 短推规划和可运行的演示。真机和大模型服务不作为本轮依赖。

**Tech Stack:** Python 3.12、gym-pusht 0.1.8、Pymunk、Shapely、unittest。

## 1. 任务循环

- [x] 在 `tests/test_pusht_agent.py` 验证：旧观测不能触发下一次动作；无进展时排除刚试过的边；`coverage == 0.95` 不判成功。
- [x] 实现 `Observation`、`Push` 和 `run_task(backend, max_pushes=...)`。观测包含序号、位姿、覆盖率；后端实现 `observe()`、`plan(excluded_sides)` 与 `execute(push)`。每轮最多执行一次 `Push`，随后必须读取新观测；无动作、异常观测和预算耗尽均给出明确终态。
- [x] 运行 `python3 -m unittest discover -s tests -p test_pusht_agent.py -v`，确认流程不依赖仿真包。

## 2. 仿真和 CPU 规划

- [x] 在 `tests/test_pusht_sim.py` 验证固定平移、旋转场景从非成功位姿出发，经实际接触后覆盖率 `> 0.95`；旋转案例必须改变物块角度。
- [x] 在 `arm_control/pusht_sim.py` 用 `PushTEnv(obs_type="state")` 做场景、观测与执行。预测和实际执行使用不同环境；在平面轮廓边上取样，计算绕行、接近、短推和退开，并用官方环境评估候选。每轮只执行所选短推，再重新观测。
- [x] 运行 `uv run --python 3.12 --no-project --with 'gym-pusht==0.1.8' python -m unittest discover -s tests -p 'test_pusht_*.py' -v`，确认仿真与任务测试通过。

## 3. 可复现验收

- [x] 暴露 `python -m arm_control.pusht_sim --scenario {translation,rotation,all}`；每轮输出起止覆盖率、动作数、停止原因，并在未通过时返回非零退出码。
- [x] 在 `README.md` 写明无需 GPU 的运行方式、默认固定起始场景及大于 95% 的验收门槛。用 README 中的命令跑完两个场景，保留实际分数：平移 34.52% → 96.16%（2 次短推），旋转 36.96% → 98.76%（3 次短推，转动 32.02°）。

## 后续验收调整：99% 与动作总数

- [x] 使用未取整的覆盖率 `>= 0.99` 验收。靠近目标时加密短推距离采样，主程序在上游 95% 门槛后继续推进直到达到 DeepArm 目标。
- [x] 列出每组正式短推次数和总计：平移 34.52% → 99.73%（4 次），旋转 36.96% → 99.42%（4 次），合计 8 次。候选试算不计入。
