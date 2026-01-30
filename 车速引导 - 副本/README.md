# 车速引导（Hierarchical Controller + Kafka/实车适配）

本目录是可运行工程根目录（Python + SUMO 场景 + Kafka/实车适配）。

## 目录结构

- `hierarchical_controller/`：核心算法（L1/L2/L0 + global 车队时距均衡）
- `taiheqiao/`、`3x1grid/`：SUMO 场景资源
- `run_algorithm_test.py`：SUMO 仿真主入口
- `run_kafka_global_control.py`：Kafka 实时闭环入口（默认 global 模式）
- `run_real_vehicle_global_demo.py`：离线单帧 demo（控制帧 JSON -> Snapshot -> Plan）
- `results/`：默认输出目录（日志/指标/图表）

核心输入/输出数据结构以 `hierarchical_controller/models.py` 为准：
- 输入：`Snapshot`（含 `vehicles[]`、`signal`、`config`）
- 输出：`Plan`（含 `per_vehicle[]`、`signal_action`、`predicted_headways`）

## 快速运行（SUMO 仿真）

前置：安装 SUMO，并设置 `SUMO_HOME`：

```bash
export SUMO_HOME=/path/to/sumo
```

运行（在本目录下）：

```bash
python run_algorithm_test.py --nogui --target-loops 1
```

输出：`results/<timestamp>/`

## Kafka 实时闭环（global）

前置：
- 安装 `kafka-python`（脚本运行必需）
- 若使用 `hierarchical_controller/kafka_adapter.py`（控制模式默认会 import），运行环境需要 `SUMO_HOME`（sumolib）

常用模式：

```bash
# 仅录制 Kafka 原始消息
python run_kafka_global_control.py --record-only

# 仅计算 headway / 距离（不下发控制）
python run_kafka_global_control.py --metrics-only

# 控制模式：Kafka -> Snapshot -> step_fleet -> 下发控制
python run_kafka_global_control.py
```

默认输出目录：`results/kafka/<timestamp>_<mode>/`
- `raw.jsonl`：原始消息落盘
- `result.jsonl`：下发控制指令落盘（控制模式）
- `metrics.jsonl`：计算结果落盘（metrics-only）

## 离线单帧 demo（实车控制帧）

```bash
python run_real_vehicle_global_demo.py \
  --config real_vehicle_examples/controller_config.json \
  --input real_vehicle_examples/control_frame_input_basic.json
```

默认输出目录：`results/real_vehicle_demo/<timestamp>/`

