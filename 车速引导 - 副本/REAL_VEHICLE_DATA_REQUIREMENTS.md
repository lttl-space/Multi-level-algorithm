# 实车部署数据需求与接口（基于当前代码审查）

本项目的算法核心对外只依赖一个输入对象 `Snapshot`，并输出一个 `Plan`：

- `Snapshot/VehicleState/SignalState/ControllerConfig` 定义：`hierarchical_controller/models.py`
- 主入口：
  - 路口/信号微调模式：`hierarchical_controller/controller.py::HierarchicalController.step(snapshot)`
  - 车队全局（global）模式：`hierarchical_controller/controller.py::HierarchicalController.step_fleet(snapshot)`

下文按“你在实车上需要采集/提供哪些数据、数据格式/单位是什么”进行整理，并给出可直接序列化为 JSON 的字段规范与示例。

---

## 0. 时间基准（非常关键）

算法内所有时间都使用**同一个绝对时间轴**（`t_now`、信号绿窗 `green_*_abs`、车辆 `target_toa` 都在同一轴上）。

- `t_now`：`float`，单位 `s`（秒），建议使用**单调递增**且可与信号侧对齐的时间（如 GNSS 时间戳/Unix epoch 秒，或统一的 NTP 同步时间）
- 只要满足：车辆侧 `t_now` 与信号侧 SPaT/预测绿窗所用的时间基准一致即可。

---

## 1. 每个控制周期的最小输入（必需）

### 1.1 Snapshot（每个 tick 1 次）

字段（与 `hierarchical_controller/models.py::Snapshot` 一致）：

- `t_now: float`：当前时刻（秒，绝对时间）
- `intersection_id: str`：
  - 路口模式：当前被控制的路口 ID（例如 `"TL_001"`）
  - global 模式：可用固定值（例如 `"FLEET"`）
- `vehicles: List[VehicleState]`：本次控制涉及的车辆列表
  - **强约束**：必须按 `order_index=0..N-1` 且 `Snapshot.validate()` 要求 `order_index` 连续
  - 约定：`order_index=0` 为**尾车(最靠后)**，`N-1` 为**首车(最靠前)**
- `signal: SignalState`：
  - 路口模式：该路口对应车流/连接的绿窗模型（必需）
  - global 模式：允许给一个“永远绿灯”的 dummy（只为通过校验）；绿波约束来自 `VehicleState.upcoming_tls`
- `config: ControllerConfig`：控制参数（静态配置，见第 3 节）
- `global_spacetime_gaps: Optional[Dict[str,float]]`：可选（见第 2.3 节）

### 1.2 VehicleState（每辆受控公交 1 条）

字段（与 `hierarchical_controller/models.py::VehicleState` 一致）：

| 字段 | 类型 | 单位 | 是否必需 | 说明 / 实车来源建议 |
|---|---:|---:|---:|---|
| `veh_id` | `str` | - | 是 | 车辆唯一 ID（车牌/车载终端 ID/编队编号） |
| `order_index` | `int` | - | 是 | 当前 tick 内的车队排序：尾车=0 → 首车=N-1（需要你在外部先排序） |
| `speed` | `float` | m/s | 是 | 自车速度（CAN/轮速/GNSS 速度融合均可） |
| `dist_to_stopline` | `float` | m | 是 | **控制“目标点”距离**：L0 用它把 `target_toa` 转成速度；<br>路口模式：到该路口停车线的距离；<br>global 模式：建议用固定控制视距（例如 `max(30m, v_max*time_step*k)`），不要求是真实停车线 |
| `at_stop` | `bool` | - | 是 | 是否在“公交站驻站服务”状态（见注意事项） |
| `dwell_elapsed` | `float` | s | 是 | 已经驻站多久（用于限制额外控停 `max_extra_dwell`） |
| `pending_stop_duration` | `float` | s | 强烈建议提供 | **剩余计划驻站时间**（未完成的基础服务时间）；<br>必须只在 `at_stop=True` 时非 0；否则置 0 |
| `global_distance` | `float` | m | global 模式必需 | 沿线路的累计里程（同一全局参考系）；用于计算车头时距/环形路段间距 |
| `accel` | `Optional[float]` | m/s² | 可选 | 自车纵向加速度（CAN/IMU；用于 jerk 约束更平滑） |
| `front_gap` | `Optional[float]` | m | 可选但建议 | 近前车（可能是社会车/同编队公交）的物理间隙；用于 L0 安全钳制 |
| `front_rel_speed` | `Optional[float]` | m/s | 可选但建议 | 相对速度：`v_front - v_self`（正值表示前车更快，间距趋于增大）；用于 L2 前馈抑振与“虚拟领航车”限速 |

#### 关于 `at_stop / pending_stop_duration` 的实车注意事项

代码里把“驻站服务时间”和“红灯/拥堵导致的停车”严格区分：

- `at_stop=True`：只用于**公交站**（开门上下客/计划发车等待）等你可控/可解释的驻站。
- 红灯停车/拥堵停车：应保持 `at_stop=False` 且 `pending_stop_duration=0`，否则会被当成“可扣除的驻站时间”，影响到达时间/速度反算。

---

## 2. 绿波/信号相关输入（按需）

### 2.1 路口模式（`step`）需要的 SignalState（每个路口 1 条）

字段（与 `hierarchical_controller/models.py::SignalState` 一致）：

| 字段 | 类型 | 单位 | 是否必需 | 说明 |
|---|---:|---:|---:|---|
| `cycle` | `float` | s | 是 | 周期长度 |
| `green_start_abs` | `float` | s | 是 | 绿灯开始的绝对时间戳 |
| `green_end_abs` | `float` | s | 是 | 绿灯结束的绝对时间戳 |
| `green_segments_abs` | `Optional[List[(float,float)]]` | s | 建议 | 多段绿灯时给出多个 `[start,end]`（绝对时间） |
| `confidence` | `float` | - | 建议 | 信号预测置信度（<0.5 会触发降级：只巡航不做微调） |
| `phase_note` | `Optional[str]` | - | 可选 | 诊断用 |

**重要约束（来自 `SignalState.validate`）**：

- `cycle > 0`
- 每段绿窗 `end > start`
- 绿窗不能“太旧”：至少有一段的 `end >= t_now - cycle`

### 2.2 global 模式要“看灯”，需要每辆车的 upcoming_tls（推荐）

global 模式下，`Snapshot.signal` 可以是 dummy；绿波约束来自 `VehicleState.upcoming_tls`（见 `hierarchical_controller/models.py` 字段说明，以及 `hierarchical_controller/network_level.py::plan_fleet_global` 的使用逻辑）。

`upcoming_tls: List[Dict]` 的每个元素建议包含：

| key | 类型 | 单位 | 是否必需 | 说明 |
|---|---:|---:|---:|---|
| `tl_id` | `str` | - | 是 | 路口 ID（RSU/信控机编号） |
| `tl_index` | `int` | - | 是 | “运动/连接/进口道”的索引或你自定义的 movement id（需与 SPaT 映射一致） |
| `tl_dist` | `float` | m | 是 | 自车到该路口停车线的距离（沿线路/车道方向） |
| `conn_state` | `str` | - | 建议 | 当前连接状态（代码仅判断 `'g'/'G'` 为绿，其余视为非绿） |
| `remaining` | `float` | s | 建议 | 到“下一次状态切换”的剩余秒数（用于估算请求幅度上限） |
| `green_segments_abs` | `List[(float,float)]` | s | 是（要用绿波约束时） | 未来若干个绿窗段（绝对时间） |

同时代码也支持单路口字段（便于快速集成）：

- `next_tl_id / next_tl_index / next_tl_dist / next_tl_conn_state / next_tl_remaining / next_tl_green_segments_abs`

### 2.3 可选：外部测得的“真实时距” global_spacetime_gaps

`Snapshot.global_spacetime_gaps: Dict[str,float]`（秒）可选：

- key：**rear bus** 的 `veh_id`
- value：该 rear bus 与其前车的**时距**（秒）

global 模式下，如果你能从外部系统（站点打点、路侧检测、V2V 共享）直接获得“时距”，建议提供；否则算法会用 `global_distance` 的几何间距做投影近似或用内部历史插值估计。

---

## 3. 静态配置（ControllerConfig）

这些不是“实时采集数据”，但实车部署必须明确配置（`hierarchical_controller/models.py::ControllerConfig`）：

| 字段 | 单位 | 说明 |
|---|---:|---|
| `v_min / v_max` | m/s | 速度上下限（算法硬约束；建议按道路限速与舒适性设定） |
| `a_min / a_max` | m/s² | 加速度上下限（`a_min` 为负） |
| `jerk_max` | m/s³ | 加加速度上限（L0 用于平滑） |
| `H_target` | s | 目标车头时距 |
| `h_min` | s | 最小安全时距（L2 约束/惩罚） |
| `delta_t_max` | s | 信号相位微调最大幅度（EXTEND/CALLBACK） |
| `horizon_cycles` | - | 信号未来周期预测长度（用于绿窗枚举） |
| `top_m` | - | L1 候选数量（路口模式用） |
| `time_step` | s | 控制周期（实车上需与实际更新频率一致） |
| `sample_per_window` | - | 每个可行窗采样点数（路口模式用） |
| `switch_penalty` | - | 方案切换惩罚（避免抖动） |
| `max_extra_dwell` | s | 最大额外控停（只对 `at_stop=True` 生效） |
| `safety_gap_min` | m | 最小物理车距（触发 L0 Safety Clamp） |
| `route_length` | m | 线路环长度（global 模式计算几何间距用） |
| `v_cruise` | m/s | 稳态巡航速度锚点（默认 15km/h） |

---

## 4. JSON 参考格式（可直接作为车端/云端接口）

### 4.1 global 模式（`step_fleet`）示例

> 说明：`signal` 用 dummy 永绿；绿波约束来自 `vehicles[].upcoming_tls`。

```json
{
  "t_now": 1700000000.5,
  "intersection_id": "FLEET",
  "vehicles": [
    {
      "veh_id": "bus_01",
      "order_index": 0,
      "dist_to_stopline": 60.0,
      "speed": 4.2,
      "accel": 0.1,
      "at_stop": false,
      "dwell_elapsed": 0.0,
      "pending_stop_duration": 0.0,
      "front_gap": 18.0,
      "front_rel_speed": -0.3,
      "global_distance": 1234.5,
      "upcoming_tls": [
        {
          "tl_id": "TL_001",
          "tl_index": 3,
          "tl_dist": 180.0,
          "conn_state": "r",
          "remaining": 7.5,
          "green_segments_abs": [[1700000010.0, 1700000025.0], [1700000070.0, 1700000085.0]]
        }
      ]
    }
  ],
  "signal": {
    "cycle": 1000000.0,
    "green_start_abs": 1700000000.5,
    "green_end_abs": 1701000000.5,
    "confidence": 1.0,
    "phase_note": "fleet_global_dummy"
  },
  "config": {
    "v_min": 2.78,
    "v_max": 13.89,
    "a_min": -2.0,
    "a_max": 1.5,
    "jerk_max": 1.0,
    "H_target": 60.0,
    "h_min": 10.0,
    "delta_t_max": 10.0,
    "horizon_cycles": 3,
    "top_m": 6,
    "time_step": 1.0,
    "sample_per_window": 5,
    "switch_penalty": 0.2,
    "max_extra_dwell": 20.0,
    "safety_gap_min": 5.0,
    "route_length": 3000.0,
    "v_cruise": 4.17
  },
  "global_spacetime_gaps": {
    "bus_01": 55.2
  }
}
```

### 4.2 路口模式（`step`）示例

> 说明：`signal` 必须是该路口、该车流连接的绿窗（绝对时间）；`vehicles[].dist_to_stopline` 是到该路口停车线的距离。

```json
{
  "t_now": 1700000000.5,
  "intersection_id": "TL_001",
  "vehicles": [
    {
      "veh_id": "bus_01",
      "order_index": 0,
      "dist_to_stopline": 180.0,
      "speed": 4.2,
      "accel": 0.1,
      "at_stop": false,
      "dwell_elapsed": 0.0,
      "pending_stop_duration": 0.0,
      "front_gap": 18.0,
      "front_rel_speed": -0.3,
      "global_distance": 1234.5
    }
  ],
  "signal": {
    "cycle": 60.0,
    "green_start_abs": 1700000010.0,
    "green_end_abs": 1700000025.0,
    "green_segments_abs": [[1700000010.0, 1700000025.0]],
    "confidence": 0.9
  },
  "config": {
    "v_min": 2.78,
    "v_max": 13.89,
    "a_min": -2.0,
    "a_max": 1.5,
    "jerk_max": 1.0,
    "H_target": 60.0,
    "h_min": 10.0,
    "delta_t_max": 10.0,
    "horizon_cycles": 3,
    "top_m": 6,
    "time_step": 1.0,
    "sample_per_window": 5,
    "switch_penalty": 0.2,
    "max_extra_dwell": 20.0,
    "safety_gap_min": 5.0,
    "route_length": 3000.0,
    "v_cruise": 4.17
  }
}
```

---

## 5. 实车侧建议的“数据获取/融合”实现提示（非强制）

- `global_distance`：建议用“线路中心线的弧长坐标 s（curvilinear abscissa）”，由 GNSS+IMU+轮速里程计融合并地图匹配到线路，保证跨车一致。
- `dist_to_stopline / tl_dist`：由地图匹配后计算到停车线的沿线距离；若仅有经纬度，可先投影到车道中心线并取弧长差。
- `front_gap/front_rel_speed`：车载毫米波雷达最直接；若队列内车车通信可补充“前车速度”提高稳定性。
- SPaT → `green_segments_abs`：若只能拿到“当前相位状态+下次切换倒计时”，也可先提供“下一段绿窗”一段即可；`horizon_cycles` 越大越需要更长时域的预测（多段）。

