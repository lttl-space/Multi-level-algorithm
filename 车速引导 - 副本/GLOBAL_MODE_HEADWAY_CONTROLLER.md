# `--control-mode global` 车头时距均衡算法（实现原理与代码架构）

本文基于当前代码实现做说明：global 模式是一套**全车队（fleet-level）的车头时距均衡速度引导**策略。它不走“路口层 L1 候选集 + L2 组合优化”的那条链路，而是直接在 L2 生成每辆车的期望速度，再由 L0 把目标时刻/速度转成可执行的速度指令（带加速度/jerk/安全钳制）。

---

## 1. 架构与数据流（调用链）

### 1.1 主要文件与职责

| 文件 | 作用（global 模式相关部分） |
|---|---|
| `run_algorithm_test.py` | 仿真侧数据适配器：采集车辆状态、排序成尾车→首车、构造 `Snapshot` 并调用 `controller.step_fleet()`；同时负责把输出速度指令写回 SUMO（`setMaxSpeed`）。 |
| `hierarchical_controller/models.py` | 数据模型定义：`Snapshot / VehicleState / ControllerConfig / Plan / VehiclePlan`。 |
| `hierarchical_controller/controller.py` | 控制器入口：`step_fleet(snapshot)` 调用 `plan_fleet_global()`（L2）然后 `apply_execution()`（L0）。 |
| `hierarchical_controller/network_level.py` | L2（global）：`plan_fleet_global()` 实现车头时距均衡的速度规划（核心算法）。 |
| `hierarchical_controller/execution_level.py` | L0：`apply_execution()` / `l0_decide_vehicle()` 把 L2 产出的 `target_toa`/`extra_dwell` 转为可执行速度，并做加速度/jerk/安全钳制。 |
| `hierarchical_controller/link_level.py` | 提供 `reachable_time_bounds()`（运动学可达性边界），供 L2/L0 夹紧到达时间/速度可达域。 |

### 1.2 global 模式控制回路

每个控制周期（tick）：

1. **采集/组包**：构造一个“全车队”的 `Snapshot`（尾车→首车），`intersection_id="FLEET"`（仅标识用）。  
   - `run_algorithm_test.py` global 分支构造 `fleet_snapshot` 并调用 `hierarchical_controller.step_fleet()`。
2. **L2（global）**：`plan_fleet_global(snapshot)` 计算每辆车的期望速度 `v_des`，并转成 `target_toa`。  
3. **L0（执行）**：`apply_execution(snapshot, plan)` 将 `target_toa` 反算成参考速度 `v_ref`，然后做加速度/jerk/安全钳制得到最终可执行速度 `exec_speed_cmd`。  
4. **执行器**（仿真里是 SUMO）：对每辆车设置最大速度或期望速度。

---

## 2. 用到的数据：字段、单位、含义

global 模式不依赖路口 L1 候选集（`link_level.build_candidates`），但仍依赖 `Snapshot/VehicleState/ControllerConfig`。

### 2.1 Snapshot

`Snapshot`（`hierarchical_controller/models.py`）关键字段：

- `t_now: float`：当前绝对时间（秒）
- `vehicles: List[VehicleState]`：全车队车辆列表（必须 `order_index=0..N-1` 连续）
- `config: ControllerConfig`：控制参数（速度/加速度/jerk/目标时距等）
- `global_spacetime_gaps: Optional[Dict[str, float]]`：可选，若提供则作为“真实时距测量值”（秒）

> 备注：`Snapshot.signal` 在 global 模式下仅用于通过 `Snapshot.validate()`，不会驱动信号优化；绿波约束来自 `VehicleState.upcoming_tls`（如果你提供）。

### 2.2 VehicleState（每辆公交）

global 模式会用到的字段（`hierarchical_controller/models.py`）：

- `veh_id: str`：车辆 ID
- `order_index: int`：队列顺序（尾车=0 → 首车=N-1）
- `speed: float`：当前速度（m/s）
- `accel: Optional[float]`：当前加速度（m/s²，可选，用于 jerk 约束更平滑）
- `global_distance: float`：线路坐标/累计里程（m），用于计算几何间距（一定要跨车一致）
- `dist_to_stopline: float`：在 global 模式中作为**控制视距/目标点距离**（m），用于把 `v_des` 转成 `target_toa`
- `front_gap: Optional[float]`：与最近前车的物理间距（m，可选，用于安全钳制与“虚拟领航车”限速）
- `front_rel_speed: Optional[float]`：相对速度 `v_front - v_self`（m/s，可选，用于前馈/抑振）
- 驻站相关：
  - `at_stop: bool`：是否处于“公交站服务驻站”状态
  - `dwell_elapsed: float`：已驻站时间（s）
  - `pending_stop_duration: float`：剩余计划驻站时间（s）

可选（用于 global 模式“看灯/绿波约束”）：

- `upcoming_tls: Optional[List[Dict]]`：多路口前视列表（按距离排序）
  - 每个元素通常包含：`tl_id / tl_index / tl_dist / conn_state / remaining / green_segments_abs`
- 或者单路口字段：`next_tl_*`

### 2.3 ControllerConfig（核心参数）

global 模式至少用到：

- `v_min, v_max`（m/s）：速度上下限
- `a_min, a_max`（m/s²）：加速度上下限（`a_min < 0 < a_max`）
- `jerk_max`（m/s³）：jerk 上限
- `H_target`（s）：目标车头时距
- `route_length`（m）：线路环长度（用于几何间距取模）
- `time_step`（s）：控制周期
- `max_extra_dwell`（s）：最大可额外控停
- `safety_gap_min`（m）：安全距离阈值
- `v_cruise`（m/s）：稳态巡航速度锚点（默认 15km/h）

---

## 3. 车头时距的定义与计算

### 3.1 车辆排序与“相邻时距”

global 模式约定：

- `vehicles[0]` 是尾车（rear），`vehicles[i+1]` 是它的前车（front）
- **只控制相邻对**：对每个 `i=0..N-2` 控制 `i → i+1` 的时距，不包含首车→尾车的环闭合时距（adjacent-only）

### 3.2 时距的两个来源（优先级）

对相邻对 `i → i+1`：

1) **优先使用真实时距测量**（如果你提供）  
\[
h_i := global\_spacetime\_gaps[\text{rear\_veh\_id}]
\]

2) 否则使用**几何间距投影时距**（用一个名义速度换算成秒）  

- 线路长度：\[
L := config.route\_length
\]
- 名义速度：\[
v_{nom} := \mathrm{clip}\left(\frac{L}{N\cdot H_{target}},\ v_{min},\ v_{max}\right)
\]
- 几何间距（取模，避免跨圈）：\[
gap_i := (d_{i+1}-d_i)\bmod L
\]
其中 \(d_i := vehicles[i].global\_distance\)  
- 投影时距：\[
h_i := \frac{gap_i}{v_{nom}}
\]

---

## 4. 控制变量与主控制律（global L2）

### 4.1 控制变量

`plan_fleet_global()` 的核心控制变量是：

1) **每辆车的期望速度** \(v_i\)（m/s）  
2) **可选额外驻站** \(extra\_dwell_i\)（s，仅 `at_stop=True` 生效）

### 4.2 误差定义

\[
e_i := h_i - H_{target}\quad (i=0..N-2)
\]

对车辆 \(i\)：

- “前向误差”：\(e_{front} = e_i\)（自己与前车之间）
- “后向误差”：\(e_{rear} = e_{i-1}\)（后车与自己之间；尾车没有后向误差）

实现中有 deadband：当 \(|e|\le 1.5s\) 时将误差视为 0（减少抖动，并有助于“稳定后回到巡航速度”）。

### 4.3 串行规划（Head→Tail，“MPC-lite”）

算法按 **首车→尾车** 反向遍历（从 `i=N-1` 到 `0`），使得后车可以引用“前车已经规划好的速度”作为参考。

速度锚点（reference/anchor）：

- 首车：\[
v_{anchor} := v_{cruise}
\]
- 非首车：\[
v_{anchor} := v^{plan}_{i+1}
\]
若前后误差都很小（balanced），则释放队列跟随约束：\[
v_{anchor} := v_{cruise}
\]

### 4.4 主速度控制律（双向 P + 前馈项）

算法使用一个双向的“时距误差 → 速度修正”控制律，并叠加前馈：

\[
v_i = v_{anchor} + k_{front}\cdot e_{front} - k_{rear}\cdot e_{rear} + k_d \cdot (v_{front}-v_{self})
\]

其中：

- \(v_{front}-v_{self}\) 对应 `front_rel_speed`（m/s）
- \(k_d\) 为前馈/阻尼增益（抑制“手风琴效应”）
- \(k_{front}, k_{rear}\) 来自速度范围与目标时距的归一化：
\[
k_{gain} = 0.8\cdot \frac{(v_{max}-v_{min})}{H_{target}},\quad
k_{front}=k_{gain},\quad
k_{rear}=0.6\cdot k_{gain}
\]

### 4.5 约束与滤波（让速度“可执行且不抖”）

在得到 \(v_i\) 后，算法会做以下约束/滤波：

1) **速度上下限**：夹紧到 \([v_{min}, v_{max}]\)
2) **虚拟领航车限速**（Dynamic Impedance）：若 `front_gap` 小于一定阈值（默认 100m）且 `front_rel_speed` 可得，则限制 \(v_i\) 不要超过前车速度 + buffer（默认 0.5m/s），防止追尾/插入社会车造成振荡
3) **jerk-aware 速度变化可达域**：使用上一周期加速度/jerk 估计本 tick 可达到的速度范围 \([v_{min\_cmd}, v_{max\_cmd}]\)，进一步夹紧
4) **轻滤波**：与上一周期 `target_speed` 做 0.7/0.3 的一阶平滑，减少速度抖动

---

## 5. 额外控停（extra dwell）的作用与规则

global 模式允许对“正在站内服务的车”发出额外控停命令（只对 `at_stop=True` 生效）：

- 若车辆 \(i\) 的**后向时距**（后车→自己）明显偏大（即后车太落后），则对自己多停一点点，给后车追赶机会  
- 实现中每次最多增加一个 tick 的额外停站（直到达到 `max_extra_dwell`）

这部分的目的不是绿波，而是作为“离散事件（发车）”的补偿手段，避免速度控制无法在短时间内拉齐队形。

---

## 6. `v_des` 如何转为 `target_toa`（global L2 → L0 接口）

global L2 不直接输出“加速度”，而输出每辆车在一个“控制视距” \(D\) 上的到达时刻：

- global 模式下的 `dist_to_stopline` 在仿真里被设为 `dist_horizon`（例如 `max(30m, max_speed*control_time)`），用于把速度意图转成 ToA（不是实际停车线）

计算过程：

1) 旅行时间（理想）：\[
t_{travel} = \frac{D}{v_i}
\]
2) 使用 `reachable_time_bounds()` 做运动学可达性夹紧（考虑 `v0/a_min/a_max/v_min/v_max`）  
3) 构造绝对到达时刻（与驻站逻辑一致）：  
\[
target\_toa = t_{now} + pending\_stop\_duration + extra\_dwell_i + t_{travel}
\]

> 这一步非常关键：`pending_stop_duration` 必须包含在 `target_toa` 里，L0 才能“扣除驻站时间后”得到正确的纯行驶时间，避免出站瞬间给出异常大速度/加速度指令。

---

## 7. L0 执行层：把 `target_toa` 变成可执行速度

对每辆车（`execution_level.py`）：

1) 先扣除驻站时间，得到纯行驶时间：
\[
time\_to\_go = target\_toa - (t_{now} + dwell) - pending\_stop
\]
2) 参考速度：
\[
v_{ref} = \frac{D}{time\_to\_go}
\]
3) 一步加速度（再做加速度/jerk 夹紧）：
\[
a_{des} = \frac{v_{ref}-v_0}{\Delta t}
\]
4) jerk 限制：
\[
|a_{cmd}-a_{prev}| \le jerk\_max\cdot \Delta t
\]
5) 安全钳制（前车距离过小直接强制减速）：
若 `front_gap < safety_gap_min`，则强制按 `a_min` 制动（保底安全）

最终输出：

- `VehiclePlan.exec_speed_cmd`：实际用于执行的速度（m/s）
- `VehiclePlan.exec_mode`：NORMAL / ACCEL_CLAMP / JERK_CLAMP / SAFETY_CLAMP / INFEASIBLE_FALLBACK（便于诊断）

---

## 8. global 模式与“绿波/信号控制”的关系（现状）

### 8.1 算法内核（`plan_fleet_global`）

global L2 **不直接控制信号灯**（`Plan.signal_action` 固定为 `KEEP`）。  
但如果你在 `VehicleState` 提供了 `upcoming_tls/green_segments_abs`，L2 会把绿灯窗口作为速度可行域约束，尽量给出“可不停车通过”的速度区间（并可在 debug 中生成对某路口的 EXTEND/CALLBACK 请求草案）。

### 8.2 仿真脚本的信号微调（`run_algorithm_test.py`）

仿真里为了“现实可行性”，在 global 模式下还有一段**外部的信号微调执行器**：

- 它从 `plan.debug["per_vehicle_signal_request"]` 读取每车对最近路口的请求（若存在），并在一个路口只选择一辆车执行 EXTEND/CALLBACK（优先 L2 明确请求，其次按“落后程度”选择）
- 这属于**脚本侧的信号控制策略**，不是 `plan_fleet_global` 的 `signal_action`

---

## 9. 小结（你可以用它做实车侧接口对齐）

global 模式的本质是：

- 以“相邻时距误差”为反馈，用速度 \(v_i\) 作为控制量，把 \(h_i\) 拉回 \(H_{target}\)
- 用 `v_cruise` 作为稳态锚点（误差小就回到 15km/h）
- 用 L0 做硬约束保证舒适性与安全性（加速度/jerk/跟驰安全）
- 绿波在 global 模式下当前是“速度可行域约束 + 可选请求提示”，信号微调由脚本侧按规则落地（实车部署时可替换为 RSU/信控机接口）

