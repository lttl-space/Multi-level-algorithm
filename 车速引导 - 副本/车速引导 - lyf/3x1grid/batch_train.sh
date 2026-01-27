#!/bin/bash
# 批量训练脚本（串行执行多个实验）

echo "=========================================="
echo "批量训练任务（libsumo 串行模式）"
echo "=========================================="
echo ""

cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main

# 定义实验列表
experiments=(
    "baseline --episodes 100 --save-every 10"
    "randomized --episodes 100 --randomize-flow --save-every 10"
    "seed42 --episodes 100 --sumo-seed 42 --save-every 10"
    "seed123 --episodes 100 --sumo-seed 123 --save-every 10"
)

# 依次执行
total=${#experiments[@]}
for i in "${!experiments[@]}"; do
    exp_num=$((i+1))
    exp_name=$(echo "${experiments[$i]}" | awk '{print $1}')
    exp_args=$(echo "${experiments[$i]}" | cut -d' ' -f2-)

    echo ""
    echo "=========================================="
    echo "实验 [$exp_num/$total]: $exp_name"
    echo "参数: $exp_args"
    echo "=========================================="
    echo ""

    # 执行训练
    python train_hrl_gnn.py $exp_args --profile

    # 检查是否成功
    if [ $? -eq 0 ]; then
        echo "✓ 实验 $exp_name 完成"
    else
        echo "✗ 实验 $exp_name 失败"
        exit 1
    fi

    # 短暂休息，让系统稳定
    sleep 2
done

echo ""
echo "=========================================="
echo "所有实验完成！"
echo "=========================================="
echo ""
echo "结果保存在 training_results/ 目录"
