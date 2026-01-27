#!/bin/bash
# libsumo性能测试脚本

echo "=========================================="
echo "libsumo 功能和性能测试"
echo "=========================================="
echo ""

cd /mnt/d/PycharmProjects/traffic_bus_RL/training_program/main

echo "【检查1】检测当前使用的库"
echo "命令: python -c 'from bus_rl_env import _USING_LIBSUMO; print(\"libsumo\" if _USING_LIBSUMO else \"TraCI\")'"
echo ""
LIB_TYPE=$(python -c 'from bus_rl_env import _USING_LIBSUMO; print("libsumo" if _USING_LIBSUMO else "TraCI")')
echo "当前使用: $LIB_TYPE"
echo ""

if [ "$LIB_TYPE" = "libsumo" ]; then
    echo "✓ 已成功导入 libsumo（高性能模式）"
else
    echo "✗ 当前使用 TraCI（兼容模式）"
    echo ""
    echo "如需安装 libsumo，请参考："
    echo "  SUMO版本 >= 1.9.0"
    echo "  pip install libsumo"
    echo ""
fi

echo ""
echo "【测试2】运行3个episode性能测试（无GUI）"
echo "命令: python train_hrl_gnn.py --episodes 3 --profile --log-every 1"
echo ""
echo "预期：如果使用libsumo，速度应比TraCI快 1.5-3倍"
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
echo "  1. 控制台开头是否显示 '[ENV] 使用 libsumo（高性能模式，不支持GUI）'"
echo "  2. [Timing] 输出中 Total 时间是否显著减少"
echo ""
echo "性能对比参考（3x1grid，1200秒episode）："
echo "  - TraCI:   ~225秒/episode (如你之前的测试)"
echo "  - libsumo: ~80-150秒/episode (预期提速 1.5-3倍)"
echo ""
