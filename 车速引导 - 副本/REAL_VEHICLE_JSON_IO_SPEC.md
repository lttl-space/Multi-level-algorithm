# 实车接口：车头时距均衡（global）算法 JSON 输入输出规范

本文面向“车头时距均衡（fleet/global）”实车部署，整理**算法核心**的 JSON 文件接口：输入 `Snapshot`、输出 `Plan`。

- 代码数据结构：`hierarchical_controller/models.py`
- global 入口：`hierarchical_controller/controller.py::HierarchicalController.step_fleet(snapshot)`
- 说明文档（更偏数据来源/采集建议）：`REAL_VEHICLE_DATA_REQUIREMENTS.md`

> 说明：本文只给出**结构/字段/单位/约束**，不依赖任何仿真（SUMO/TraCI）数据字段。

---

## 1. 时间基准（强约束）

算法内部所有时间字段必须在**同一个绝对时间轴**上：

- 输入：`t_now`、`signal.green_*_abs`、`vehicles[].upcoming_tls[].green_segments_abs`
- 输出：`per_vehicle[].target_toa`

建议使用统一授时（如 GNSS/NTP 对齐后的 Unix epoch 秒），并保证信号侧绿窗预测与车端 `t_now` 同基准。

---

## 2. 输入文件：`snapshot.json`（Snapshot）

### 2.1 顶层结构（Snapshot）

| 字段 | 类型 | 必需 | 单位 | 说明 |
|---|---|---:|---|---|
| `t_now` | number | 是 | s | 当前控制时刻（绝对时间） |
| `intersection_id` | string | 是 | - | global 模式建议固定 `"FLEET"`（仅标识用） |
| `vehicles` | array\<VehicleState\> | 是 | - | 受控车辆列表（必须按 `order_index` 连续） |
| `signal` | SignalState | 是 | - | **global 模式仅用于通过校验**；可给“永远绿灯”的 dummy |
| `config` | ControllerConfig | 是 | - | 控制参数（静态配置） |
| `global_spacetime_gaps` | object | 否 | s | `{rear_veh_id: headway_seconds}`，提供“真实时距测量值” |

**一致性约束（对应 `Snapshot.validate()`）：**

- `vehicles` 非空，且 `vehicles[].order_index` 必须恰好为 `0..N-1`（连续）。
- `vehicles[].dist_to_stopline >= 0`，`vehicles[].speed >= 0`，`vehicles[].dwell_elapsed >= 0`，`front_gap` 若给出则 `>=0`。
- `config` 约束：`0 < v_min <= v_max`，`a_min < 0 < a_max`，`jerk_max > 0`，`H_target > 0`，`time_step > 0` 等（详见 `hierarchical_controller/models.py::Snapshot.validate`）。
- `signal` 需要通过 `SignalState.validate(t_now)`（见下节）。

### 2.2 车辆结构（VehicleState）

global 模式用到的关键字段如下（括号内为单位）：

| 字段 | 类型 | 必需 | 单位 | 说明 |
|---|---|---:|---|---|
| `veh_id` | string | 是 | - | 车辆唯一 ID |
| `order_index` | integer | 是 | - | **0=尾车** … **N-1=首车**（需要外部先排序） |
| `speed` | number | 是 | m/s | 自车速度 |
| `accel` | number\|null | 否 | m/s² | 自车纵向加速度（用于 jerk 约束更平滑） |
| `dist_to_stopline` | number | 是 | m | global 模式下作为“控制视距/目标点距离 D”（用于把速度意图转成 `target_toa`） |
| `global_distance` | number | 是（global） | m | 线路坐标/累计里程（跨车一致），用于计算相邻几何间距 |
| `front_gap` | number\|null | 否（建议） | m | 与最近前车的物理间隙（用于安全钳制/虚拟领航车限速） |
| `front_rel_speed` | number\|null | 否（建议） | m/s | 相对速度 `v_front - v_self`（前馈/阻尼） |
| `at_stop` | boolean | 是 | - | 是否处于“公交站服务驻站”状态（红灯/拥堵停车不要置 true） |
| `dwell_elapsed` | number | 是 | s | 已驻站时间（用于 `max_extra_dwell` 限制） |
| `pending_stop_duration` | number | 强烈建议 | s | 剩余计划驻站时间（只在 `at_stop=true` 时为非 0；否则置 0） |

#### 可选：绿波/信号前视（不用于“信号控制”，仅用于速度可行域约束）

提供任一即可：

1) `upcoming_tls`：多路口前视列表（按距离递增排序）  
2) `next_tl_*`：仅最近一个路口的简化字段

`upcoming_tls[]` 每项建议字段：

| key | 类型 | 必需 | 单位 | 说明 |
|---|---|---:|---|---|
| `tl_id` | string | 是 | - | 路口 ID（RSU/信控机编号） |
| `tl_index` | integer | 是 | - | movement/连接索引（需与你的 SPaT 映射一致） |
| `tl_dist` | number | 是 | m | 自车到该路口停车线距离（沿线路方向） |
| `conn_state` | string\|null | 否（建议） | - | 当前连接状态（代码按 `'g'/'G'` 视为绿） |
| `remaining` | number\|null | 否（建议） | s | 到下一次状态切换剩余时间（可用于限幅/诊断） |
| `green_segments_abs` | array\<[number, number]\> | 是（使用绿波约束时） | s | 未来若干段绿窗（绝对时间） |

### 2.3 信号结构（SignalState）

| 字段 | 类型 | 必需 | 单位 | 说明 |
|---|---|---:|---|---|
| `cycle` | number | 是 | s | 周期长度 |
| `green_start_abs` | number | 是 | s | 绿灯开始（绝对时间） |
| `green_end_abs` | number | 是 | s | 绿灯结束（绝对时间） |
| `green_segments_abs` | array\<[number, number]\>\|null | 否（建议） | s | 多段绿窗（绝对时间） |
| `phase_note` | string\|null | 否 | - | 诊断备注 |
| `confidence` | number | 否 | - | 置信度（<0.5 时部分模式会降级；global 模式一般只做记录） |

**校验约束（对应 `SignalState.validate(t_now)`）：**

- `cycle > 0`
- 若提供 `green_segments_abs`：每段满足 `end > start`，且单段长度不超过 `cycle`；并且“不过期”（至少有一段的 `end >= t_now - cycle`）。
- 若只提供单段 `[green_start_abs, green_end_abs)`：同样要求 `end > start`、长度不超过 `cycle`、不过期。

> global 模式不依赖 `signal` 做控制，你可以提供一个“永远绿灯”的 dummy（但字段仍需满足上述校验）。

### 2.4 控制参数（ControllerConfig）

| 字段 | 类型 | 单位 | 说明 |
|---|---|---:|---|
| `v_min / v_max` | number | m/s | 速度上下限（硬约束） |
| `a_min / a_max` | number | m/s² | 加速度上下限（要求 `a_min<0<a_max`） |
| `jerk_max` | number | m/s³ | jerk 上限（用于平滑） |
| `H_target` | number | s | 目标车头时距 |
| `h_min` | number | s | 最小安全时距（主要用于路口模式；global 中用于一致配置） |
| `time_step` | number | s | 控制周期（与实车更新频率一致） |
| `max_extra_dwell` | number | s | 最大额外控停（只对 `at_stop=true` 生效） |
| `safety_gap_min` | number | m | 跟驰安全距离阈值（触发强制减速） |
| `route_length` | number | m | 线路环长度（global 计算几何间距用） |
| `v_cruise` | number | m/s | 稳态巡航速度锚点（误差小会回到该速度） |
| `delta_t_max/horizon_cycles/top_m/sample_per_window/switch_penalty` | number/integer | - | 同一套配置项保留（global 不用于信号微调，但结构需要可复用） |

---

## 3. 输出文件：`plan.json`（Plan）

### 3.1 顶层结构（Plan）

| 字段 | 类型 | 必需 | 单位 | 说明 |
|---|---|---:|---|---|
| `t_now` | number | 是 | s | 回传本次计划对应时刻（应等于输入 `t_now`） |
| `intersection_id` | string | 是 | - | 回传标识（global 为 `"FLEET"`） |
| `signal_action` | SignalAction | 是 | - | global 模式固定 `{"action":"KEEP","delta_t":0}` |
| `per_vehicle` | array\<VehiclePlan\> | 是 | - | 每辆车的控制输出 |
| `predicted_headways` | array\<number\> | 是 | s | global 模式为相邻时距（长度通常为 `N-1`） |
| `objective_breakdown` | object | 是 | - | 代价/诊断指标（数值键值对） |
| `infeasible_flag` | boolean | 是 | - | 是否不可行（global 当前实现一般为 false） |
| `notes` | array\<string\> | 否 | - | 诊断信息 |
| `debug` | object\|null | 否 | - | 可选调试载荷（JSON 可序列化；**不建议作为刚性接口依赖**） |

### 3.2 信号动作（SignalAction）

| 字段 | 类型 | 单位 | 说明 |
|---|---|---:|---|
| `action` | `"KEEP" \| "GREEN_EXTEND" \| "GREEN_CALLBACK"` | - | global 固定 `"KEEP"` |
| `delta_t` | number | s | 调整幅度（`>=0`） |
| `cost` | number | - | 代价（实现里默认取 `abs(delta_t)`） |

### 3.3 单车输出（VehiclePlan）

| 字段 | 类型 | 单位 | 说明 |
|---|---|---:|---|
| `veh_id` | string | - | 车辆 ID |
| `target_toa` | number | s | 目标到达时刻（绝对时间），到达“控制视距/目标点距离 D” |
| `extra_dwell_cmd` | number | s | 额外控停（仅 `at_stop=true` 时有效，且不超过 `max_extra_dwell - dwell_elapsed`） |
| `exec_speed_cmd` | number | m/s | **最终建议速度指令**（已做 v/a/jerk/安全钳制） |
| `target_speed` | number | m/s | 执行层用于回传的参考速度（与 `exec_speed_cmd` 可能不同） |
| `target_accel` | number | m/s² | 执行层回传的加速度指令（用于 jerk 记忆与诊断） |
| `exec_mode` | string | - | `NORMAL / ACCEL_CLAMP / JERK_CLAMP / SAFETY_CLAMP / INFEASIBLE_FALLBACK` |

---

## 4. 建议的文件组织（仅约定，不影响算法内核）

- 输入：`snapshot.json`（UTF-8，无 BOM）
- 输出：`plan.json`（UTF-8，无 BOM）
- 若你需要增加 `schema_version / source / trace_id` 等包头字段，建议在**适配层**封装，传入算法前剥离成 `Snapshot`，算法输出 `Plan` 后再封装回外部协议。

