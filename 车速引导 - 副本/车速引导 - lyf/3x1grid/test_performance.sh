#!/bin/bash
# 性能监控测试脚本

echo "=========================================="
echo "性能监控功能测试"
echo "=========================================="
echo ""

cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main

echo "【测试1】运行3个episode，启用性能监控"
echo "命令: python train_hrl_gnn.py --episodes 3 --profile --log-every 1"
echo ""
echo "预期输出："
echo "  - 每个episode结束时打印[Timing]统计"
echo "  - 训练结束时生成performance_profile.json"
echo ""
echo "按回车开始测试..."
read

python train_hrl_gnn.py --episodes 3 --profile --log-every 1

echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="
echo ""
echo "请检查："
echo "  1. 控制台是否有[Timing]输出"
echo "  2. 输出目录中是否有performance_profile.json"
echo ""
echo "示例输出位置："
echo "  training_results/hrl_gnn_train_YYYYMMDD_HHMMSS/performance_profile.json"
echo ""
