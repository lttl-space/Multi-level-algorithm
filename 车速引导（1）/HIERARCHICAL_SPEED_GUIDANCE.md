
###  L1 路段层：可达性与绿窗计算 (Link Level)

**目标**：计算车辆 $i$ 在当前路段尽头（停车线）的可行到达时间范围 $[t_{min}, t_{max}]$，并与信号灯绿波交集。

1.  **物理可达性 (Physical Reachability)**
    *   假设车辆以最大能力加速/减速，计算物理极限到达时间：
    *   $$t_{min} = t_{now} + \frac{D_{stop}}{v_{max}} \quad \text{(最快到达)}$$
    *   $$t_{max} = t_{now} + \frac{D_{stop}}{v_{min}} \quad \text{(最慢到达)}$$
    *   (*注：实际代码中使用更精细的运动学预测 `_predict_reachability`*)

2.  **绿窗修正 (Green Window Adjustment)**
    *   给定信号动作 $a \in \{KEEP, EXTEND, CALLBACK\}$，调整绿灯区间 $[G_{start}, G_{end}]$：
        *   **KEEP**: $[G_{start}, G_{end}]$
        *   **EXTEND**: $[G_{start}, G_{end} + \Delta t]$
        *   **CALLBACK**: $[G_{start} - \Delta t, G_{end} - \Delta t]$
    *   **可行候选集 (Candidate)**：
        $$ Window_{feasible} = [t_{min}, t_{max}] \cap [G'_{start}, G'_{end}] $$
    *   若交集为空，则该动作不可行。

###  L2 协同层：全局优化 (Network Level)

**目标**：确定唯一的信号动作 $A^*$ 和每辆车的最佳到达时刻 $T^*_i$。

1.  **代价函数 (Cost Function)**
    总代价
    $$J = w_{signal} \cdot |\Delta t| - w_{energy} \cdot \sum \left[ (h_i - H_{target}) \cdot (v_{rear} - v_{front}) \right]$$

2.  **求解策略**
    *   遍历所有信号动作 $a$。
    *   对每个动作，在车辆的可行窗 $Window_{feasible}$ 内采样 $T_i$。
    *   选取使 $J$ 最小的组合 $\{A^*, T^*_1, T^*_2, \dots\}$。

### L0 执行层：动力学控制 (Execution Level)

**目标**：将目标时刻 $T^*_i$ 转化为具体的加速度/速度指令。

1.  **参考速度 (Reference Speed)**
    $$ v_{ref} = \frac{D_{stop}}{T^*_i - t_{now}} $$

2.  **加速度指令 (Acceleration Command)**
    $$ a_{cmd} = \frac{v_{ref} - v_{current}}{\Delta t_{step}} $$

3.  **约束截断 (Clamping)**
    *   **动力学**: $a_{cmd} \in [a_{min}, a_{max}]$
    *   **加加速度 (Jerk)**: $|a_{cmd} - a_{prev}| \le J_{max} \cdot \Delta t$
    *   **安全跟驰**: 若 $Gap_{front} < Gap_{min}$，强制 $a_{cmd} = a_{min}$ (刹车)。
