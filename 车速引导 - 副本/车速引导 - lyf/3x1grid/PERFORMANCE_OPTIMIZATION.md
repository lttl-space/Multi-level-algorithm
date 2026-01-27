# HRL+GNN训练性能优化方案

## 问题描述
训练一个episode需要很长时间，而单独运行SUMO仿真很流畅，说明瓶颈在TraCI通信和GNN计算上。

## 性能瓶颈分析

### 1. GNN特征频繁重建 ⭐⭐⭐ (最大瓶颈)
**现状**：每个宏观步（5秒）都重建GNN特征
- 1200秒episode = 240次GNN计算
- 每次包括：状态提取 + 图构建 + GNN前向 + Meta前向

**开销估算**：
- `get_env_state_for_gnn()`: ~20-50ms (3个交叉口，大量TraCI调用)
- `construct_graph()`: ~5-10ms
- `gnn_encoder()`: ~10-20ms (HeteroGNN 3层)
- `meta_controller()`: ~5ms
- **总计**: 40-85ms/宏观步 × 240步 = 9.6-20.4秒/episode

### 2. 状态提取冗余
**现状**：每次`get_env_state_for_gnn()`都从SUMO获取完整状态
- 3个TL × (队列长度4车道 + 相位信息 + 等待时间)
- 所有公交车位置、速度、加速度
- 社会车辆统计

### 3. TraCI通信频率
- Bus每1秒决策：1200次`env.step()`
- 每次step包含多次TraCI调用

## 优化策略（按优先级）

---

### ⭐ 优先级1：降低GNN更新频率

**方法A：增大GNN更新间隔**

当前：每5秒更新一次GNN
建议：每15-30秒更新一次

```python
# train_hrl_gnn.py collect_experience函数中

# 新增GNN更新间隔
GNN_UPDATE_INTERVAL = 15.0  # 秒（可调：10/15/30）
last_gnn_update_time = 0.0

# 在宏观步循环中
if env.simulation_time - last_gnn_update_time >= GNN_UPDATE_INTERVAL:
    gnn_feats = _build_gnn_features(env, graph_constructor, gnn_encoder,
                                     meta_controller, device, enable_grad=False)
    last_gnn_update_time = env.simulation_time
# 否则复用上一次的gnn_feats
```

**预期效果**：
- 15秒间隔：240次 → 80次，节省 67% GNN计算
- 30秒间隔：240次 → 40次，节省 83% GNN计算

**风险**：GNN特征滞后，可能影响决策质量（建议先从15秒试起）

---

**方法B：仅在关键时刻更新GNN** (更激进)

```python
def should_update_gnn(env, last_update_time, interval=15.0):
    """决定是否需要更新GNN"""
    # 1. 时间间隔检查
    if env.simulation_time - last_update_time < interval:
        return False

    # 2. 关键事件触发（可选）
    # - 有公交车即将通过交叉口
    # - 相位发生切换
    # - 队列长度剧变

    return True
```

---

### ⭐ 优先级2：缓存状态提取结果

**问题**：`get_env_state_for_gnn()`每次都重新从SUMO获取所有状态

**解决**：在`BusRLEnvironment`中缓存状态

```python
# bus_rl_env.py

class BusRLEnvironment:
    def __init__(self, ...):
        # ...
        self._cached_gnn_state = None
        self._cache_timestamp = -1.0
        self.cache_ttl = 5.0  # 缓存5秒有效

    def get_env_state_for_gnn(self, force_refresh=False):
        """获取GNN环境状态（带缓存）"""
        if (not force_refresh and
            self._cached_gnn_state is not None and
            self.simulation_time - self._cache_timestamp < self.cache_ttl):
            return self._cached_gnn_state

        # 重新构建状态
        state = self._build_env_state()
        self._cached_gnn_state = state
        self._cache_timestamp = self.simulation_time
        return state
```

**预期效果**：如果5秒内多次调用（如调试），避免重复TraCI调用

---

### ⭐ 优先级3：优化TraCI批量调用

**问题**：多次单独调用TraCI接口

**解决**：使用TraCI的批量接口

```python
# 不好的做法：
for lane_id in lanes:
    queue = traci.lane.getLastStepHaltingNumber(lane_id)
    wait_time = traci.lane.getWaitingTime(lane_id)

# 好的做法：
lane_ids = list(lanes)
queues = traci.lane.getLastStepHaltingNumber(lane_ids)  # 批量调用
wait_times = traci.lane.getWaitingTime(lane_ids)
```

**注意**：需要检查你的TraCI版本是否支持批量调用，SUMO 1.19可能需要逐个调用。

---

### 优先级4：SUMO配置优化

修改 `3x1grid/cross.sumocfg`:

```xml
<time>
    <!-- 将step-length从0.1改为0.5或1.0 -->
    <step-length value="1.0"/>  <!-- 原来0.1，改为1.0 -->
</time>

<processing>
    <!-- 禁用不必要的统计 -->
    <no-internal-links value="true"/>  <!-- 不追踪路口内部 -->
    <lanechange.duration value="0"/>    <!-- 瞬间换道，减少计算 -->
</processing>

<report>
    <!-- 减少日志输出 -->
    <verbose value="false"/>  <!-- 改为false -->
    <no-step-log value="true"/>
    <no-warnings value="true"/>  <!-- 新增 -->
</report>
```

**预期效果**：
- step-length=1.0：仿真速度提升约5-10倍
- 注意：需要相应调整RL代码中的时间步假设

---

### 优先级5：使用libsumo替代TraCI

**TraCI**：基于Socket的进程间通信（有序列化/反序列化开销）
**libsumo**：直接链接SUMO库（无通信开销）

```python
# 修改 bus_rl_env.py
try:
    import libsumo as traci  # 优先使用libsumo
    print("[ENV] 使用libsumo（高性能）")
except ImportError:
    import traci
    print("[ENV] 使用TraCI（兼容模式）")
```

**预期效果**：TraCI调用速度提升 50-300%

**注意**：
- libsumo不支持并行仿真（一个进程只能一个实例）
- SUMO 1.9+才支持libsumo

---

### 优先级6：并行化episode采集（可选）

如果有多个CPU核心：

```python
# 使用multiprocessing并行收集多个episode
from multiprocessing import Pool

def collect_episode_worker(args):
    """Worker进程：收集一个episode"""
    # 注意：每个进程需要独立的SUMO实例
    # libsumo不支持，必须用TraCI + 不同端口
    pass

# 并行收集
with Pool(processes=4) as pool:
    results = pool.map(collect_episode_worker, episode_configs)
```

**限制**：libsumo不支持多进程，需要TraCI + 多端口

---

## 推荐实施顺序

### 第一步：快速验证（1小时）
1. 增大GNN更新间隔到15秒
2. SUMO step-length改为1.0

**预期提速**：3-5倍

### 第二步：进阶优化（2-4小时）
3. 实现状态缓存
4. 尝试libsumo

**预期提速**：5-10倍（累计）

### 第三步：极致优化（如果还不够快）
5. 批量TraCI调用
6. 事件驱动的GNN更新

---

## 性能监控代码

在`collect_experience`中添加计时：

```python
import time

def collect_experience(...):
    timers = {
        "gnn_build": 0.0,
        "tl_decision": 0.0,
        "bus_decision": 0.0,
        "env_step": 0.0,
        "total": 0.0,
    }

    t_start = time.time()

    # ... 在关键部分计时 ...

    # GNN构建
    t0 = time.time()
    gnn_feats = _build_gnn_features(...)
    timers["gnn_build"] += time.time() - t0

    # env.step
    t0 = time.time()
    next_obs, rewards, dones, infos = env.step(actions_to_send)
    timers["env_step"] += time.time() - t0

    # ...

    timers["total"] = time.time() - t_start

    return {
        ...,
        "timers": timers,  # 返回性能数据
    }

# 在训练循环中打印
result = collect_experience(...)
print(f"[Timing] GNN: {result['timers']['gnn_build']:.2f}s, "
      f"Step: {result['timers']['env_step']:.2f}s, "
      f"Total: {result['timers']['total']:.2f}s")
```

---

## 优化效果预估

| 优化方案 | 预期加速比 | 实施难度 | 风险 |
|---------|-----------|---------|------|
| GNN间隔15s | 1.5x | 极低 | 低 |
| GNN间隔30s | 2x | 极低 | 中 |
| step-length=1.0 | 5x | 低 | 低（需调整代码） |
| 状态缓存 | 1.2x | 中 | 极低 |
| libsumo | 1.5-3x | 中 | 中（兼容性） |
| 批量TraCI | 1.1-1.5x | 高 | 低 |

**综合效果**：GNN间隔15s + step-length=1.0 = **7.5倍加速**

---

## 实施示例

修改`train_hrl_gnn.py`的`collect_experience`函数：

```python
def collect_experience(...):
    # === 新增：性能优化配置 ===
    GNN_UPDATE_INTERVAL = 15.0  # GNN更新间隔（秒）
    last_gnn_update_time = -float('inf')

    # 初始GNN特征
    gnn_feats = _build_gnn_features(env, graph_constructor, gnn_encoder,
                                     meta_controller, device, enable_grad=False)
    last_gnn_update_time = env.simulation_time

    while not done:
        # ... TL决策 ...
        # ... 微步循环 ...

        # === 宏观步结束：按需更新GNN ===
        if not done:
            if env.simulation_time - last_gnn_update_time >= GNN_UPDATE_INTERVAL:
                gnn_feats = _build_gnn_features(env, graph_constructor, gnn_encoder,
                                                 meta_controller, device, enable_grad=False)
                last_gnn_update_time = env.simulation_time
            # 否则保持使用旧的gnn_feats
```

---

## 注意事项

1. **GNN间隔太大的风险**：
   - 交通状态变化快时，GNN特征滞后
   - 建议监控训练曲线，如果收敛变差则减小间隔

2. **step-length调整**：
   - 改为1.0后，需要确保代码中的时间假设一致
   - 检查`micro_steps_per_macro = 5`是否仍然合理

3. **libsumo限制**：
   - 无法GUI可视化
   - 无法并行多个仿真
   - 需要重新编译安装

4. **调试建议**：
   - 先用小episode数测试（如10个episode）
   - 对比优化前后的训练曲线，确保性能没下降
