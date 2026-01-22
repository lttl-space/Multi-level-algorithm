# 多层级公交速度引导算法（--algo hierarchical）说明

本文档只描述分层算法（不涉及规则算法）。核心目标是在多辆公交同时运行时，通过“时空车头时距”与信号微调实现车头时距均衡与稳定运行。

## 总体流程（每个仿真步）
1. **TraCI采样**：`run_algorithm_test.py` 获取公交位置、速度、前车间距、下一路口信息。
2. **轨迹更新**：用 `traci.vehicle.getDistance()` 更新全局轨迹；计算“时空车头时距”。
3. **构造快照**：按下一路口分组公交，生成 `HierSnapshot`（同一路口一组）。
4. **L1可行域**：计算每车到达该路口的可行时间窗与速度区间。
5. **L2协同优化**：在同一信号动作约束下联合选择目标到达时间，优化车头时距。
6. **L0执行裁剪**：根据速度/加速度/jerk/跟驰约束生成可执行速度。
7. **执行控制**：设置车辆最大速度与信号相位时长。
8. **指标采集与可视化**：记录时距/停车/信号/建议速度等并输出图表。

## 车头时距均衡的实现方式
### 1) 时空车头时距 h(s)（真实同位置时距）
- 轨迹记录：`MetricsCollector.update_trajectory()` 保存每辆车的 `(global_dist, time)`。
- 计算方式：当后车位于 `s_rear`，查前车轨迹插值出 `t_front(s_rear)`，得到  
  **h(s) = t_now - t_front(s_rear)**。`metrics_collector.py`
- 该值用于：
  - 实时车头时距曲线绘制（避免低速导致的无穷大尖刺）。
  - L2优化中的“headway基础值”（通过 `global_spacetime_gaps` 传入）。

### 2) L2协同优化中的头时距
- `hierarchical_controller/network_level.py::l2_decide()`  
  - 内部相邻车对：优先用 `h(s)` 作为基准，叠加当前计划延迟 `delay`，得到预测 headway。  
  - 环回 headway：头车对尾车的“环上时距”同样通过 `global_spacetime_gaps` 注入。
- 目标函数：对 `H_target` 做平方误差 + 邻接平衡，并叠加信号代价/驻站代价/切换惩罚。
- 约束：尾→首排序的 ToA 满足 `T[i] >= T[i+1]`，且满足 `h_min`。

## 文件职责与关键函数
### `run_algorithm_test.py`（主流程）
- 数据采样与分组：`_sort_buses_tail_to_head()`、`get_algorithm_input()`
- 轨迹与 h(s)：`MetricsCollector.update_trajectory()` / `calculate_spacetime_headway()`
- 快照构造：`HierSnapshot(...)`（按路口分组）
- 执行控制：设置车辆速度与 `setPhaseDuration()`

### `hierarchical_controller/`（核心算法）
- `models.py`：数据结构（`Snapshot`/`VehicleState`/`SignalState`/`Plan`）
- `link_level.py`（L1）  
  - `l1_perceive()`：构建绿窗（支持多段绿窗）  
  - `reachable_time_bounds()` / `l1_predict()`：物理可达时间  
  - `l1_decide()`：生成候选到达窗与速度区间
- `network_level.py`（L2）  
  - `l2_decide()`：枚举候选并协同优化头时距  
  - `plan_network()`：信号置信度降级逻辑
- `execution_level.py`（L0）  
  - `l0_decide_vehicle()`：速度/加速度/jerk/跟驰裁剪  
  - `apply_execution()`：输出可执行速度
- `controller.py`  
  - `HierarchicalController.step()`：L1→L2→L0总控  
  - `_update_history_and_compute_gaps()`：组内备用 h(s) 计算

### `metrics_collector.py`
- 站点时距（用于直方图）：`calculate_headway_stats()`
- 实时时空时距：`update_trajectory()` + `calculate_spacetime_headway()`

### `visualization.py`
- 车头时距直方图：`plot_headway_histogram()`（站点到达时距）
- 实时车头时距：`plot_realtime_headway()`（时空时距）

## 文件关系（简图）
```
run_algorithm_test.py
  ├─ network_extractor.py  →  road_info / tl_info
  ├─ MetricsCollector      →  h(s) + 指标
  └─ hierarchical_controller/
       ├─ link_level (L1)
       ├─ network_level (L2)
       ├─ execution_level (L0)
       └─ controller (总控)
visualization.py  ←  results/metrics_report.json + algo_io.jsonl
```

## 备注
- `headway_histogram` 使用“站点到达时距”，而实时曲线使用“时空时距 h(s)”。
- 时空时距依赖全局轨迹；若轨迹不足，会自动跳过（不记录），避免不实尖刺。
