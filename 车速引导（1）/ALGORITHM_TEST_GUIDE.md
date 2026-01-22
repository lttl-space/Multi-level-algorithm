# 多层级协同算法测试指南

## 算法概述

当前实现的是**三层（L1/L2/L0）分层级车头时距均衡算法**：

- **路段层（Link Level）**: 针对最近信号灯生成绿波可行候选集
- **路网层（Network Level）**: 在候选集上做组合优化，平衡车头时距、速度扰动、信号干预
- **执行层（Execution Level）**: 输出速度引导和信号灯控制策略

## 快速开始

### 1. 基本运行（使用默认参数）

```bash
# 无GUI模式（推荐）
python run_algorithm_test.py --nogui --target-loops 3

# 带GUI模式（可视化仿真过程）
python run_algorithm_test.py --target-loops 3

# 使用libsumo加速（仅无GUI）
python run_algorithm_test.py --libsumo --target-loops 3
```

### 2. 调整算法参数

#### 基本参数

```bash
python run_algorithm_test.py --nogui \
  --expected-headway 90 \      # 期望车头时距（秒）
  --min-speed 2.78 \            # 最小速度 10 km/h
  --max-speed 5.56 \            # 最大速度 20 km/h
  --control-time 10 \           # 信号灯控制范围（秒）
  --target-loops 3              # 运行圈数
```

#### 分层级算法参数（L1/L2/L0）

```bash
python run_algorithm_test.py --nogui \
  --a-min -2.5 \                # 最小加速度 (m/s^2)
  --a-max 1.2 \                 # 最大加速度 (m/s^2)
  --jerk-max 1.0 \              # 最大加加速度 (m/s^3)
  --h-min 30 \                  # 最小时距约束 (s)
  --delta-t-max 10 \            # 信号微调上限 (s)，默认=control-time
  --horizon-cycles 3 \          # 绿窗向前看的周期数
  --top-m 3 \                   # 每动作候选数 (L1)
  --sample-per-window 5 \       # 每窗采样点数 (L2)
  --switch-penalty 0.1 \        # 计划切换惩罚
  --max-extra-dwell 60 \        # 站点额外停站上限 (s)
  --safety-gap-min 7            # 最小物理车距 (m)
```

## 参数调优建议

### 搜索与稳定性参数（影响求解质量/速度）

| 参数 | 默认值 | 说明 | 调优建议 |
|------|--------|------|---------|
| `--horizon-cycles` | 3 | 绿窗前瞻周期数 | 增大→更稳但更慢 |
| `--top-m` | 3 | 每动作候选数（L1） | 增大→更优但更慢 |
| `--sample-per-window` | 5 | 每窗采样点数（L2） | 增大→更优但更慢 |
| `--switch-penalty` | 0.1 | 计划切换惩罚 | 增大→更平滑，过大可能滞后 |

### 执行与安全参数（影响舒适/安全）

| 参数 | 默认值 | 说明 | 调优建议 |
|------|--------|------|---------|
| `--a-min` | -2.5 | 最小加速度 | 绝对值减小→更舒适 |
| `--a-max` | 1.2 | 最大加速度 | 减小→更平顺 |
| `--jerk-max` | 1.0 | 最大加加速度 | 减小→更平稳 |
| `--h-min` | 30 | 最小时距约束 | 增大→更保守 |
| `--max-extra-dwell` | 60 | 额外停站上限 | 增大→更易拉开时距 |
| `--safety-gap-min` | 7 | 最小物理车距 | 增大→更安全 |

### 信号控制参数

| 参数 | 默认值 | 说明 | 调优建议 |
|------|--------|------|---------|
| `--delta-t-max` | control-time | 信号微调上限 | 增大→更强干预 |
| `--tl-control-min-interval` | 2.0 | 最小动作间隔 | 增大→更少干预 |

**性能 vs 质量**：
- **快速测试**: `--horizon-cycles 2 --top-m 2 --sample-per-window 3`
- **高质量**: `--horizon-cycles 4 --top-m 4 --sample-per-window 7`

## 输出文件

运行后在 `results/` 目录生成：

### 核心指标
- `metrics_report.json` - 完整评价指标
  - `headway`: 站点到达时距统计
  - `realtime_headway`: 实时车头时距统计
  - `traffic_light`: 信号灯通过统计
  - `speed`: 速度统计

### 可视化图表

#### 算法IO诊断（判断算法是否生效）
- `algoio_speed_guidance.png` - 实际速度 vs 推荐速度 vs 已设置MaxSpeed
- `algoio_effectiveness.png` - 速度引导效果评估（散点图+偏差分布）
- `algoio_strategy_timeline.png` - 算法策略时间线
- `algoio_input_availability.png` - 输入数据可用性诊断（4个面板）
- `algoio_input_details.png` - 输入数据详情（路段长度、信号灯配时）
- `algoio_tl_actions.png` - 信号灯控制动作
- `algoio_hier_feasibility.png` - 分层级可行性/绿窗命中/执行夹紧诊断

#### 性能评价
- `headway_timeline.png` - 各站点车头时距变化
- `realtime_headway.png` - 实时车头时距（时间间隔+空间间隔）
- `speed_profile.png` - 速度曲线
- `comprehensive_radar.png` - 综合评价雷达图

#### 详细分析
- `control_tracking.png` - 控制跟踪（实际速度 vs 指令速度）
- `tls_interaction.png` - 信号灯交互（距离 vs 状态）
- `stop_distribution.png` - 停车分布
- `headway_histogram.png` - 时距分布直方图

### 调试数据
- `algo_io.jsonl` - 算法IO日志（每2秒一条记录）
- `algo_debug_snapshot.json` - 最后一次快照+数据质量统计

## 如何判断算法效果

### 1. 速度引导是否生效

查看 `algoio_effectiveness.png`：
- **左图（散点图）**: 点应沿对角线分布（实际速度跟随推荐速度）
- **右图（偏差分布）**: 平均偏差接近0，平均绝对偏差<5 km/h

查看 `algoio_speed_guidance.png`：
- 实际速度（黑线）应跟随推荐速度（橙色虚线）变化
- 已设置MaxSpeed（紫色点线）应与推荐速度一致

### 2. 车头时距是否均衡

查看 `realtime_headway.png`：
- **上图（时间间隔）**: 曲线应趋向期望时距（绿色虚线）
- **下图（空间间隔）**: 曲线应相对稳定，不剧烈波动

查看 `headway_timeline.png`：
- 各站点时距应接近期望值（绿色虚线）
- 偏差应随时间减小

查看 `metrics_report.json` 中的 `realtime_headway`:
```json
{
  "realtime_headway": {
    "time_gap_mean": 90.5,      // 应接近 expected_headway
    "time_gap_std": 12.3,        // 标准差越小越稳定
    "distance_gap_mean": 250.0
  }
}
```

### 3. 信号灯控制是否合理

查看 `algoio_tl_actions.png`：
- 显示实际执行的信号灯调整动作
- 调整幅度应在 `control_time` 范围内

查看 `algo_debug_snapshot.json` 中的 `tl_control_stats`:
```json
{
  "tl_control_stats": {
    "5": 15,  // GREEN_EXTENSION 执行次数
    "6": 8    // GREEN_CALLBACK 执行次数
  }
}
```

### 4. 输入数据是否可获取

查看 `algoio_input_availability.png`（4个面板）：
- **面板①**: TLS默认值使用数 = 0 表示正常
- **面板②**: 前方信号灯数量 > 0 表示有数据
- **面板③**: 剩余距离应随时间递减
- **面板④**: 绿色点表示正常获取，黄色/红色表示回退

## 常见问题

### Q1: 只有两辆公交车出现？
A: 检查 `guoqi.rou.xml` 中的发车配置，确保三辆车的 `depart` 时间正确（0, 90, 180秒）。

### Q2: 速度引导不生效？
A: 查看 `algoio_input_availability.png` 面板④，如果大量红色点说明数据获取失败。

### Q3: 车头时距不收敛？
A: 尝试增加搜索质量并放宽控制动作：
```bash
python run_algorithm_test.py --nogui --horizon-cycles 4 --top-m 4 --sample-per-window 7 --delta-t-max 12
```

### Q4: 仿真运行很慢？
A: 使用libsumo或降低搜索复杂度：
```bash
python run_algorithm_test.py --libsumo --horizon-cycles 2 --top-m 2 --sample-per-window 3
```

### Q5: 信号灯控制太频繁？
A: 增大最小动作间隔或收紧微调上限：
```bash
python run_algorithm_test.py --nogui --tl-control-min-interval 4 --delta-t-max 6
```

## 高级用法

### 对比实验

```bash
# 实验1: 默认参数
python run_algorithm_test.py --nogui --seed 42 --target-loops 5
mv results results_default

# 实验2: 重视时距均衡
python run_algorithm_test.py --nogui --seed 42 --target-loops 5 \
  --horizon-cycles 4 --top-m 4 --sample-per-window 7 --delta-t-max 12
mv results results_headway_focused

# 实验3: 平滑驾驶
python run_algorithm_test.py --nogui --seed 42 --target-loops 5 \
  --switch-penalty 0.3 --jerk-max 0.6 --a-max 0.8
mv results results_smooth_driving

# 对比 metrics_report.json 中的指标
```

### 批量测试

```bash
#!/bin/bash
for top_m in 2 3 4; do
  for samples in 3 5 7; do
    python run_algorithm_test.py --nogui --seed 42 \
      --top-m $top_m --sample-per-window $samples \
      --target-loops 3
    mv results "results_top${top_m}_samp${samples}"
  done
done
```

## 技术细节

### 分层级控制流程

1. **L1 路段层**：计算车辆到最近停止线的可达时间窗，并与绿窗求交得到候选域。  
2. **L2 协同层**：枚举全局信号动作，联合选择各车 `target_toa`，约束顺序与最小时距。  
3. **L0 执行层**：将 `target_toa` 转换为速度/加速度指令，并做 v/a/jerk/安全夹紧。

### 组合优化复杂度

- 单路口复杂度约为 `actions * top_m^N * sample_per_window^N`。
- 以 3 辆车、`top_m=3`、`sample_per_window=5` 为例：约 `2 * 27 * 125 = 6750` 组合。
- 可通过降低 `--top-m` / `--sample-per-window` / `--horizon-cycles` 进一步加速。

### 数据口径一致性

- **站点到达时距**: 同一站点相邻车辆的到达时间差（离散）
- **实时车头时距**: 每 0.1 秒计算的空间间隔/后车速度（连续）
- **L2 预测 headway**: `hierarchical_controller` 输出的 `predicted_headways`（规划尺度）

三者口径不同，但用于共同评估时距均衡效果。
