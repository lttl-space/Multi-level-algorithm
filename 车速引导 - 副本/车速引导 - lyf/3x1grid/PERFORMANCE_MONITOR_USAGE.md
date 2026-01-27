# 性能监控功能使用说明

## 功能概述

性能监控功能已集成到`train_hrl_gnn.py`中，可以帮助识别训练过程中的性能瓶颈。

## 启用方法

在训练命令中添加`--profile`参数：

```bash
cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main

# 基础性能监控测试（3个episode，无GUI）
python train_hrl_gnn.py --episodes 3 --profile

# 完整训练（10个episode，启用性能监控）
python train_hrl_gnn.py --episodes 10 --profile --save-every 5
```

## 输出内容

### 1. 实时控制台输出

每个episode结束时，会在控制台打印性能统计：

```
[Ep 1/3] TL_Reward=45.23, Bus_Reward=123.45, Meta_Reward=0.567, Steps=1200, Time=65.3s
[Timing] Total: 62.1s, GNN: 18.5s (29.8%, 240次), Step: 35.2s (56.7%)
         TL决策: 3.2s (5.2%), Bus决策: 2.8s (4.5%), 存储: 1.5s (2.4%), 其他: 0.9s (1.4%)
```

**字段说明**：
- **Total**: episode总耗时
- **GNN**: GNN构建总耗时 (百分比, 调用次数)
- **Step**: env.step调用总耗时 (百分比)
- **TL决策**: 信号灯决策总耗时
- **Bus决策**: 公交车决策总耗时
- **存储**: 经验存储总耗时
- **其他**: 其他未分类时间

### 2. JSON文件输出

训练结束后，会在输出目录生成`performance_profile.json`：

```json
{
  "summary": {
    "num_episodes": 3,
    "avg_episode_time": 62.3,
    "avg_gnn_time": 18.2,
    "avg_gnn_count": 240.0,
    "avg_gnn_per_call": 0.076,
    "avg_step_time": 35.5,
    "avg_step_count": 1200.0,
    "avg_step_per_call": 0.030,
    "avg_tl_decision_time": 3.1,
    "avg_bus_decision_time": 2.9,
    "avg_store_time": 1.4,
    "avg_other_time": 1.0
  },
  "per_episode": [
    {
      "episode_total_time": 62.1,
      "gnn_build_time": 18.5,
      "gnn_build_count": 240,
      ...
    },
    ...
  ]
}
```

**summary字段**：所有episode的平均统计
**per_episode字段**：每个episode的详细统计

### 3. 训练结束汇总

```
[Profile] 性能统计已保存到 .../performance_profile.json
[Profile] 平均每episode耗时: 62.3s
          其中GNN: 18.2s (29.2%)
          其中Step: 35.5s (57.0%)
```

## 分析性能瓶颈

### 如果GNN占比过高（>30%）

**症状**：
```
[Timing] Total: 65.0s, GNN: 25.0s (38.5%, 240次), Step: 30.0s (46.2%)
```

**优化方案**：
1. 降低GNN更新频率（从5秒改为15-30秒）
2. 查看`PERFORMANCE_OPTIMIZATION.md`中的"方案1"

### 如果env.step占比过高（>60%）

**症状**：
```
[Timing] Total: 65.0s, GNN: 12.0s (18.5%), Step: 45.0s (69.2%)
```

**优化方案**：
1. 增大SUMO step-length（从0.1改为1.0）
2. 使用libsumo替代TraCI
3. 查看`PERFORMANCE_OPTIMIZATION.md`中的"方案2"和"方案3"

### 如果整体时间过长

**正常参考值**（3x1grid，1200秒episode，无GUI）：
- step-length=0.1: 60-90秒/episode
- step-length=1.0: 10-15秒/episode

如果远超此值，检查：
1. 是否开启了GUI（`--gui`会显著降低速度）
2. 是否有其他后台进程占用CPU
3. 网络流量是否过大（`balanced_flow.rou.xml`约3900 veh/h）

## 测试建议

### 快速性能测试（5分钟）

```bash
# 3个episode，无GUI，启用性能监控
python train_hrl_gnn.py --episodes 3 --profile --log-every 1
```

### 对比测试（验证优化效果）

```bash
# 测试1：当前配置
python train_hrl_gnn.py --episodes 3 --profile

# 测试2：增大step-length后
# 修改 3x1grid/cross.sumocfg 中 step-length 为 1.0
python train_hrl_gnn.py --episodes 3 --profile

# 对比两次的 performance_profile.json
```

## 故障排查

**问题1：性能统计未输出**

检查：
- 是否添加了`--profile`参数
- 控制台是否有错误信息

**问题2：JSON文件未生成**

检查：
- 训练是否正常完成（没有中断）
- 输出目录是否有写入权限

**问题3：统计数据异常**

如果某个模块时间为0或异常大：
- 检查是否有异常终止
- 运行更多episode（至少3个）以获得稳定统计

## 性能监控开销

性能监控本身的开销：
- CPU开销：<1%（使用`perf_counter`，约1-2微秒/次）
- 内存开销：可忽略（仅存储统计数据）
- 建议：生产训练时可关闭，调优时开启

## 下一步

1. 运行3个episode的性能测试
2. 查看控制台输出，识别最大瓶颈
3. 根据`PERFORMANCE_OPTIMIZATION.md`应用相应优化
4. 再次测试验证效果
