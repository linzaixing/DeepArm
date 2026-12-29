# DeepArm PushT 接入 XR-Harness

实际链路：**当前 Agent → 官方 XR Cerebellum `/mcp` 的 `rap` 工具 → 官方 RAP v3 服务 → DeepArm PushT 仿真**。DeepArm 通过上游 `rap-runtime` 的 `Runtime` 和 `start_server` 发布真实能力；Cerebellum 使用上游代码，无需改源码或配置模型服务。测试环节不使用真实机械臂或 GPU。

## 代码位置

- `arm_control/pusht_rap.py`：DeepArm 的 RAP 执行端，发布画面、状态、试推和执行能力。
- `arm_control/pusht_live.py`：供调用方指定一次推送的仿真逻辑和画面渲染；不会替 Agent 选择动作。
- `tools/pusht_xrh.py`：通过 Cerebellum 注册设备和调用官方工具的命令行入口；它不会直接调用 DeepArm 或绕过平台。
- `tests/test_pusht_rap.py`：使用上游 RAP 客户端验收发现、JPEG、只读试推、写入回执、重发幂等以及过期回合/观测拒绝。

| 能力 | 行为 |
| --- | --- |
| `camera.front.rgb` | 返回带目标轮廓和接触边编号的仿真 JPEG。可与状态在同一批读取。 |
| `robot.pusht_state` | 返回物块姿态、目标、实际覆盖率、`episode_id` 和 `revision`。 |
| `robot.pusht_preview` | 用读请求的 `options` 在副本中试算一个指定动作。只返回预测，不推动正式场景。 |
| `robot.pusht_push` | 执行一个指定的短推并退开。动作参数引用同一个回合和最新观测；过期请求被拒绝。 |
| `environment.description/state/reset` | 通过 RAP 内置环境接口查询任务和回合，或重置到已声明的平移/旋转场景。 |

执行回执只证明该次短推完成；是否达成目标，仍以退开后重新读取的重叠率 **至少 99%** 为准。

## 本地启动和注册

上游验收版本是 [`4156958d06ce5a6acf6c74662d5933430df7d534`](https://github.com/X-Square-Robot/xr-harness/tree/4156958d06ce5a6acf6c74662d5933430df7d534)。已有上游检出时可直接设置 `XRH_ROOT` 指向它。

```bash
export XRH_ROOT="$HOME/code/xr-harness"
git clone https://github.com/X-Square-Robot/xr-harness.git "$XRH_ROOT"
git -C "$XRH_ROOT" checkout --detach 4156958d06ce5a6acf6c74662d5933430df7d534
```

**终端一（DeepArm 根目录）：**启动 PushT RAP 执行端。

```bash
XRH_ROOT="$HOME/code/xr-harness"
uv run --python 3.12 --no-project --with "$XRH_ROOT/rap-runtime" --with 'gym-pusht==0.1.8' python -m arm_control.pusht_rap --scenario rotation --bind 127.0.0.1:15555
```

**终端二：**启动官方 Cerebellum，使用单独的本地数据目录。

```bash
XRH_ROOT="$HOME/code/xr-harness"
cd "$XRH_ROOT/xr-cerebellum"
CEREBELLUM_DATA_ROOT="$XRH_ROOT/var/deeparm-pusht-platform" PYTHONPATH=cerebellum uv run --python 3.12 --no-project --with-requirements requirements-platform.txt --with ../rap-runtime python -m client serve --host 127.0.0.1 --port 15506
```

**终端三（DeepArm 根目录）：**注册指定设备。后续调用始终指向这台设备，不切换已有的全局执行设备。

```bash
python3 tools/pusht_xrh.py register --address 127.0.0.1:15555
python3 tools/pusht_xrh.py describe
python3 tools/pusht_xrh.py observe --image pusht-before.jpg
```

PushT 是二维接触仿真，没有手臂关节、夹爪或双臂轨迹接口。当前上游会把它归入 `input` 类，不能从通用动作页选为默认运动执行器；**以设备 ID 指定的官方 `/mcp` RAP 调用可以读图、试推和实际写入**。这不依赖伪造关节字段或兼容 VLA 的声明。

## 走一遍工具闭环

用第一次观测返回的 `episode_id`，在默认 `rotation` 场景试一推。初始 `revision` 是 0。

```bash
EPISODE=$(python3 tools/pusht_xrh.py observe | python3 -c 'import json,sys; print(json.load(sys.stdin)["episode_id"])')
python3 tools/pusht_xrh.py try --episode "$EPISODE" --revision 0 --side 1 --fraction 0.48 --angle 18 --distance 38
python3 tools/pusht_xrh.py push --episode "$EPISODE" --revision 0 --side 1 --fraction 0.48 --angle 18 --distance 38 --request-id pusht-first
python3 tools/pusht_xrh.py observe --image pusht-after.jpg
```

打开两张图对比；正式场景的版本应在正式推送后从 0 变为 1。每个新动作采用新的 `request_id`，请求结果未知时先按 ID 查询，不换 ID 重发。继续运行时复读当前 `episode_id` 和 `revision`，再由 Agent 指定下一推。用该设备的 `environment.reset` 能开启新回合，或重启执行端回到选定场景。

## 已验证结果

通过未修改的官方 Cerebellum `/mcp` 复验此前看图选出的 5 次正式推送。每次试推后确认正式观测版本未变，执行后重新从同一入口取得 JPEG 和实际状态。额外提交一次过期动作得到拒绝，覆盖率和观测版本均未改变。

| 正式短推 | 0（起始） | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 实际重叠率 | 36.9619% | 52.9533% | 62.3262% | 92.1837% | 95.4934% | **99.1358%** |

这里验收的是官方 Cerebellum + RAP 链路。没有启动 XR Brain 作为模型宿主，也没有验证真机或 VLA。

```bash
uv run --python 3.12 --no-project --with "$HOME/code/xr-harness/rap-runtime" --with 'gym-pusht==0.1.8' python -m unittest discover -s tests -p 'test_pusht_*.py' -v
```
