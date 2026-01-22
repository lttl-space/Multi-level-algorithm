#!/bin/bash
# 并行训练脚本（使用 TraCI 支持多终端同时运行）

echo "=========================================="
echo "并行训练模式（TraCI）"
echo "=========================================="
echo ""
echo "⚠️  警告：并行训练会强制使用 TraCI，速度比 libsumo 慢"
echo "   - libsumo: ~14秒/episode"
echo "   - TraCI:   ~225秒/episode"
echo ""
echo "建议："
echo "  - 如果实验少（<5个），使用 batch_train.sh（串行，快）"
echo "  - 如果实验多（>=5个）且有多核CPU，可用此脚本（并行，慢但总时间短）"
echo ""
read -p "是否继续并行训练？(y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main

# 导出环境变量，强制使用 TraCI
export USE_TRACI=1

echo ""
echo "=========================================="
echo "启动并行训练任务"
echo "=========================================="
echo ""

# 实验1：baseline
echo "启动实验1: baseline"
gnome-terminal -- bash -c "
    export USE_TRACI=1
    cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main
    echo '【实验1】baseline'
    python train_hrl_gnn.py --episodes 100 --save-every 10 --profile
    echo '实验1完成，按任意键关闭'
    read
" &

sleep 2

# 实验2：randomized flow
echo "启动实验2: randomized flow"
gnome-terminal -- bash -c "
    export USE_TRACI=1
    cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main
    echo '【实验2】randomized flow'
    python train_hrl_gnn.py --episodes 100 --randomize-flow --save-every 10 --profile
    echo '实验2完成，按任意键关闭'
    read
" &

sleep 2

# 实验3：seed 42
echo "启动实验3: seed 42"
gnome-terminal -- bash -c "
    export USE_TRACI=1
    cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main
    echo '【实验3】seed 42'
    python train_hrl_gnn.py --episodes 100 --sumo-seed 42 --save-every 10 --profile
    echo '实验3完成，按任意键关闭'
    read
" &

echo ""
echo "=========================================="
echo "所有任务已在新终端中启动"
echo "=========================================="
echo ""
echo "提示："
echo "  - 每个实验在独立终端中运行"
echo "  - 可使用 htop 或 top 监控 CPU 使用率"
echo "  - 结果保存在 training_results/ 目录"
echo ""
