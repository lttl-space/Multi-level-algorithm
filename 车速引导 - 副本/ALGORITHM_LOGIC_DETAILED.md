# 公交车速引导与多车时距均衡算法详解

本文档详细介绍了本项目实现的**分层协同车速引导算法**（Hierarchical Speed Guidance），重点阐述如何通过分层架构实现多车时距（Headway）的全局均衡，并说明各核心文件的职责与实现逻辑。

## 1. 算法核心逻辑：如何实现时距均衡？

本算法并非让每辆车简单地“追赶”固定的目标时刻（如时刻表），而是采用**动态协同（Dynamic Coordination）**机制。

### 1.1 核心思想
*   **全局感知 (Global Perception)**：基于所有车辆当前的实时位置（时空轨迹），计算两辆车之间的真实**时空时距 (Space-Time Headway)**。
*   **协同机制 (Cooperative Control)**：
    *   **追踪 (Tracking)**：每辆车试图调整速度，使其与前车的时距接近目标值（如 100s）。
    *   **均衡 (Balancing)**：更重要的是，算法会惩罚“时距不均”。如果 $Bus\_A$ 和 $Bus\_B$ 离得太近，而 $Bus\_B$ 和 $Bus\_C$ 离得太远，算法会指令 $Bus\_B$ 减速，$Bus\_A$ 加速，从而自发形成均匀的队形。
*   **分层求解 (Hierarchical Solving)**：
    *   **L1 路段层**：负责“能不能到”。计算每辆车在红绿灯前的物理可行到达窗口（考虑红绿灯相位）。
    *   **L2 网络层**：负责“怎么走最好”。在L1提供的可行窗口内，搜索一组最优的到达时刻 $\{T_1, T_2, T_3\}$，使得全局代价 $J$ 最小。

### 1.2 全局代价函数 (Cost Function)
$$ J = w_{align} \cdot J_{align} + w_{balance} \cdot J_{balance} + w_{signal} \cdot J_{signal} $$

*   **$J_{align}$（追踪项）**：$\sum (Headway_i - H_{target})^2$。让时距接近期望值。
*   **$J_{balance}$（均衡项）**：$\sum (Headway_i - Headway_{avg})^2$。**这是多车均衡的关键**，强迫所有车辆之间的间距保持一致。
*   **$J_{signal}$（信号项）**：惩罚过度频繁或大幅度的信号灯调整。

---

## 2. 代码架构与文件职责

系统主要由以下模块构成：

| 模块/文件 | 核心职责 | 对应算法层级 |
| :--- | :--- | :--- |
| **`run_algorithm_test.py`** | **主控程序**：仿真循环、数据组装、状态更新 | L0 (输入) |
| **`network_extractor.py`** | **感知模块**：从SUMO提取路网、信号灯、车辆信息 | Perception |
| **`hierarchical_controller/`** | **核心算法包** | |
| ├── **`controller.py`** | **总控制器**：串联L1/L2，提供统一接口 | Manager |
| ├── **`link_level.py`** | **L1 路段层**：计算单车可行域、绿窗预测 | L1 Solver |
| ├── **`network_level.py`** | **L2 网络层**：多车协同决策、代价函数计算 | L2 Solver |
| ├── **`models.py`** | **数据模型**：定义Snapshot, Plan, SignalState等 | Data Structure |
| **`metrics_collector.py`** | **评价模块**：计算时空时距、生成报表 | Evaluation |

---

## 3. 详细实现流程与函数解析

### 3.1 `run_algorithm_test.py` (仿真主循环)
这是算法的入口，负责“喂数据”和“执行指令”。

*   **关键位置**：`while True:` 循环内部。
*   **步骤 1：构建时空轨迹**
    *   调用 `collector.update_trajectory(bus_id, dist, time)`，记录每辆车的 `(距离, 时间)` 历史。
    *   调用 `collector.calculate_spacetime_headway()`，计算所有相邻车辆的**全局时距** (`global_spacetime_gaps`)。
    *   **作用**：建立了多车协同的基础数据——我们知道每辆车离前车到底有多远（时间上）。
*   **步骤 2：组装 Snapshot**
    *   使用 `extractor.get_algorithm_input()` 获取路段限速、红绿灯状态。
    *   构建 `HierSnapshot` 对象，包含：车辆状态、信号灯状态、全局时距表。

### 3.2 `hierarchical_controller/controller.py` (总控)
*   **函数**：`step(snapshot)`
*   **逻辑**：
    1.  调用 `link_level.l1_predict`：获取每辆车的L1候选方案。
    2.  调用 `network_level.l2_decide`：进行全局决策。
    3.  返回 `Plan`：包含每辆车的建议速度和信号灯的调整建议。

### 3.3 `hierarchical_controller/link_level.py` (L1: 可行性分析)

#### 3.3.1 运动学预测公式 (Kinematic Prediction)
函数 `reachable_time_bounds` 采用 **两阶段运动学模型** 计算车辆通过剩余距离 $D$ 的物理极限时间。

1.  **最短行程时间 ($T_{min}$)**：策略是“尽快加速到 $v_{max}$ 并保持”。
    *   加速段距离：$D_{acc} = \frac{v_{max}^2 - v_0^2}{2 a_{max}}$
    *   **情况 A**: 若 $D \le D_{acc}$（还没加速到顶就到了）：
        *   解方程 $D = v_0 t + \frac{1}{2} a_{max} t^2$ 求 $t$。
    *   **情况 B**: 若 $D > D_{acc}$（加速后还有匀速段）：
        *   $t_{acc} = \frac{v_{max} - v_0}{a_{max}}$
        *   $t_{cruise} = \frac{D - D_{acc}}{v_{max}}$
        *   $T_{min} = t_{acc} + t_{cruise}$

2.  **最长行程时间 ($T_{max}$)**：策略是“尽快减速到 $v_{min}$ 并保持”。
    *   减速段距离：$D_{dec} = \frac{v_0^2 - v_{min}^2}{2 |a_{min}|}$
    *   类似于 $T_{min}$，根据 $D$ 是否足以完成减速过程，分两段计算。

3.  **绝对时刻转换**：
    *   $t_{min\_abs} = t_{now} + T_{min} + t_{pending\_stop}$
    *   $t_{max\_abs} = t_{now} + T_{max} + t_{dwell\_slack} + t_{pending\_stop}$
    *   *(注：$t_{pending\_stop}$ 为前方未完成站点的预计停站时长)*

#### 3.3.2 绿窗修正逻辑
    3.  **求交集**：物理窗口 $\cap$ 绿灯窗口 = **可行候选集 (Candidates)**。
    *   **输出**：告诉 L2 层，“这辆车在这些时间段内能通过路口”。会导致 L2 层的搜索空间被限定在“必然能过绿灯”的范围内。

### 3.4 `hierarchical_controller/network_level.py` (L2: 协同决策)
**这是算法的大脑，时距均衡发生在这里。**

*   **函数**：`l2_decide(snapshot, candidates, ctx)`

#### 3.4.1 组合搜索与时距推演
1.  **采样与组合**：
    算法使用 `itertools.product` 遍历所有可能的车辆通过时刻组合 $T = \{T_{bus1}, T_{bus2}, ...\}$。
2.  **未来时距预测 (Headway Prediction)**：
    对于任意两辆相邻车（后车 $i$，前车 $i+1$），假设它们分别在 $T_i$ 和 $T_{i+1}$ 时刻到达停车线。
    *   后车当前距离停车线 $D_i$，标准行程时间 $t_{nominal, i} = D_i / v_{max}$。
    *   前车当前距离停车线 $D_{i+1}$，标准行程时间 $t_{nominal, i+1} = D_{i+1} / v_{max}$。
    *   **相对延误 (Delay)**：$\delta_i = T_i - (t_{now} + t_{nominal, i})$
    *   **预测时距**：
        $$ H_{new} = H_{current\_spacetime} + \delta_i - \delta_{i+1} $$
    *   *物理含义：如果后车比标准时间晚到（延误大），前车准点，则两车间距会拉大。*

#### 3.4.2 代价函数详解 (Cost Function)
总代价 $J$ 是由加权项组成的：

$$ J = w_{align} \cdot J_{align} + w_{balance} \cdot J_{balance} + w_{signal} \cdot J_{signal} + J_{switch} + J_{penalty} $$

#### 3.4.2.1 参数定义与计算细节

| 参数符号 | 含义 | 计算方法/来源 | 物理意义 |
| :--- | :--- | :--- | :--- |
| **$H_{target}$** | **目标时距** | 用户设定 (如 100s) | 理想情况下，每辆车应保持的时间间隔。 |
| **$H_{new, i}$** | **预测时距** | $H_{current} + \delta_i - \delta_{i+1}$ | 假如按计划执行，车辆 $i$ 和 $i+1$ 在未来的间距。 |
| **$\delta_i$** | **相对延误** | $T_{plan, i} - (t_{now} + D_i/v_{max})$ | 车辆 $i$ 比“极速狂奔”慢了多少秒。 |
| **$\bar{H}_{new}$** | **平均预测时距** | $\frac{1}{N} \sum H_{new, i}$ | 当前车队的平均疏密程度。 |
| **$\Delta t$** | **信号调整量** | 决策变量 (搜索得出) | 绿灯延后(+)或提前截断(-)的秒数。 |
| **$w_{align}$** | **追踪权重** | 设定值 (0.8) | **锚点强度**：越大约束车辆接近 $H_{target}$。 |
| **$w_{balance}$** | **均衡权重** | 设定值 (1.2) | **阻尼强度**：越大约束车辆间距一致 (防振荡)。 |
| **$w_{switch}$** | **切换权重** | 设定值 (0.5) | **惯性**：防止决策频繁跳变 (Chattering)。 |

1.  **追踪代价 ($J_{align}$)**：
    $$ J_{align} = \sum_{i} (H_{new, i} - H_{target})^2 $$
    使得每辆车尽量接近设定的目标时距（如 100s）。

2.  **均衡代价 ($J_{balance}$)**：
    $$ J_{balance} = \sum_{i} (H_{new, i} - \bar{H}_{new})^2 $$
    其中 $\bar{H}_{new}$ 是所有预测时距的平均值。此项迫使所有间距趋于一致，是消除“串车”现象的关键。

3.  **信号代价 ($J_{signal}$)**：
    $$ J_{signal} = |\Delta t| $$
    惩罚调整时间，偏好不做调整 ($\Delta t=0$)。

4.  **切换惩罚 (Switching Cost)**：
    为了防止上一帧决定“延长绿灯”，下一帧突然决定“截断红灯”，引入状态机惩罚：
    $$ Cost_{switch} = w_{switch} \cdot [ \mathbb{I}(Action \ne Action_{prev}) + \frac{|\Delta t - \Delta t_{prev}|}{\Delta t_{max}} ] $$

5.  **择优**：选择 $J$ 最小的组合作为最终决策。

#### 3.4.3 设计哲学与冲突分析 (Design Rationale)
为什么同时需要 **追踪项 ($J_{align}$)** 和 **均衡项 ($J_{balance}$)**？它们是否矛盾？

1.  **各司其职**：
    *   **$J_{align}$ (锚点 Anchor)**：负责引入**外部参考系**。如果没有它，系统可能有无穷多组解满足“完全均衡”（例如所有人一起停车，或者所有人以极慢速度蠕行，间距都一样）。$Align$ 给了系统一个明确的“设定点” (Set Point)，防止系统漂移。
    *   **$J_{balance}$ (阻尼 Stabilizer)**：负责维持**内部稳定性**。在环形或长路段交通中，**串列不稳定性 (String Instability)** 是最大也是最致命的问题（即头车的微小扰动被后车放大）。$Balance$ 像弹簧一样将车队连接起来，强迫它们“共进退”。

2.  **冲突与权衡**：
    *   **何时冲突？** 当物理条件（如限速、红灯、拥堵）导致无法达成目标时距 $H_{target}$ 时，两者会发生激烈冲突。
        *   $Align$ 说：“哪怕前面红灯，我也要加速，因为我不够 100s！”（导致急刹急停）
        *   $Balance$ 说：“大家都慢，你也别冲那么快，保持队形！”（导致整体缓慢）
    *   **解决方案**：通过调节权重 $w_{align}$ 和 $w_{balance}$ 来解决。
        *   若 $w_{balance} \gg w_{align}$（当前配置）：系统优先保证队形整齐，即便整体偏慢（"Slower is Faster" 效应，通过平滑流量反而提高实际吞吐）。
        *   若 $w_{align} \gg w_{balance}$：系统退化为各自为战的贪婪算法，容易引发幽灵堵车。

### 3.5 `hierarchical_controller/models.py` (数据结构)
定义了通信协议，确保各模块理解一致。
*   `Snapshot`：此时此刻路网的快照。
*   `SignalAction`：{KEEP, GREEN_EXTEND, GREEN_CALLBACK}，定义了如何调整红绿灯。
*   `Plan`：最终输出，包含每辆车的 `target_toa` (目标到达时刻)。

---

## 4. 总结：各文件关系图

```mermaid
graph TD
    A[run_algorithm_test.py] -->|1. 提供车辆/信号状态| B(controller.py)
    A -->|2. 计算并提供全局时空时距| B
    B -->|3. 请求单车可行绿窗| C(link_level.py)
    C -->|4. 返回L1候选集| B
    B -->|5. 请求全局最优解| D(network_level.py)
    D -->|6. 搜索&评估代价(均衡时距)| D
    D -->|7. 返回最优Plan| B
    B -->|8. 返回控制指令| A
    A -->|9. 执行控制(Traci)| SUMO
    A -->|10. 记录指标| E(metrics_collector.py)
```

**多车均衡的实现要点**：
不在于强行指定某辆车开多少速度，而在于 `network_level.py` 在挑选方案时，会**同时看所有车**。如果方案导致车距变得不均匀，那个方案的 Score 就会很低，自然就被淘汰了。最终选出来的方案，天然就是兼顾了通过性与均衡性的。
