# 小模型 HL 预算消融实验（论文配套代码）

本目录是论文草案 [`docs/paper/小模型HL预算消融-论文草案.md`](../../docs/paper/小模型HL预算消融-论文草案.md) 的全部实验代码与结果，**不参与 `arm_control/` 运行时代码**，仅作复现与评审用。

> 说明：这些文件从实验工作区导出，唯一改动是把硬编码的绝对路径改成 `Path(__file__).resolve().parent`（因此在本目录下运行会把 `runs/` 生成在本目录）。

---

## 目录结构

```text
hl_pusht_exp/
├── param_spec.py            23 维混合基因（18 连续 + 5 离散开关）的编码/解码/变异
├── sim_core.py              2D Push-T 物理执行、AST 沙箱、语法笔误修复、批量评估
├── optimizer.py             内层混合基因进化器（不调用 LLM）
├── hl_runner.py             外层 HL 会话主循环（C1–C4）、提示词、精英回滚、预算记账
├── llm_client.py            本地 Strata / OpenAI 兼容端点客户端
├── render_utils.py          失败案例左右对比图渲染（cv2）
├── policy_sandbox.py        三维侧独立 AST 沙箱（不依赖 gym-pusht）
├── orchestrator.py          2D 全量实验编排 + 隐藏测试集评估 + C0 匹配预算对照
├── orchestrator_weak.py     弱骨架对照（C0w vs C3w）
├── transfer_3d.py           2D→3D 适配器与 DeepArm pusht_mujoco 评测
├── transfer_3d_batch.py     三维批量评测入口
├── skeleton_clean.py        统一初始骨架（强，含旋转预测/凹角/绕障/记忆）
├── skeleton_weak.py         弱骨架（仅摘除「偏心推产生旋转」这一条洞见）
├── analyze_results.py       统计聚合（中位数 / IQR / 各条件汇总）
├── build_report.py          生成 results/REPORT.md 与内联 SVG 曲线图
├── check_weak.py            骨架基线对比工具
├── manage_procs.py          进程清理（避免误杀 Strata 服务）
├── seeds.json               四集种子：train 32 / val 32 / test 200 / shift_goal 100
├── strata-128k-vision.json  本地模型启动配置（128K 上下文 + 视觉）
└── results/
    ├── REPORT.md            实验报告（含主结果表与三维迁移表）
    ├── test_results.json    200 隐藏测试种子 + 100 随机目标种子的逐会话结果
    ├── all_sessions.json    16 个 LLM 会话的完整摘要（含预算账本）
    ├── c0_curve.json        零 LLM 纯进化的 56 个验证集检查点
    ├── c0w_curve.json       弱骨架纯进化的 30 个验证集检查点
    ├── weak_results.json    弱骨架对照（C0w vs C3w）的隐藏测试结果
    └── transfer3d_summary.json  三维迁移聚合结果（已去除逐局明细）
```

## 运行方式

依赖通过 `uv` 离线装配，不需要改动系统环境：

```bash
# 2D 全量：4 条件 × 4 独立会话，4 路并发，每会话 75 分钟墙钟预算
uv run --offline -q --python 3.12 --no-project --with 'gym-pusht==0.1.8' \
  python -u orchestrator.py --mode full --sessions 4 --iters 60 --workers 5

# 三维迁移（冻结策略，零 LLM 调用）
uv run --offline -q --python 3.12 --no-project --with 'mujoco==3.3.7' \
  --with 'shapely' --with 'opencv-python' python -u transfer_3d_batch.py

# 汇总与出图
python analyze_results.py && python build_report.py
```

本地模型需先以 `strata-128k-vision.json` 启动，监听 `http://127.0.0.1:8080/v1/chat/completions`。

## 实验设计的三个要点

1. **预算轴三元组**：墙钟 / token（含 reasoning）/ 物理 rollout（episodes、pushes、steps）同时记账，避免「零 LLM 打平 LLM」这类结论忽略预算轴。
2. **模型看不到验证集**：Val 只归 Harness 用于精英回滚与冠军保留，模型仅见 Train 指标；Test 200 个种子全程隐藏。
3. **条件间单变量**：C1→C2 只加图文诊断反馈；C2→C3 只加内层参数进化；C3→C4 只开思考。

## 已知局限

见论文草案 §6（6 项风险与待补实验），其中「LLM 净贡献」由 `orchestrator_weak.py` 的弱骨架对照负责关闭。
