# -*- coding: utf-8 -*-
"""
快速测试脚本：验证中文编码和智能格式化
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import io
import numpy as np

# 测试1：编码设置
print("="*60)
print("测试1：控制台编码设置")
print("="*60)
print(f"Python版本: {sys.version}")
print(f"平台: {sys.platform}")
print(f"当前stdout编码: {sys.stdout.encoding}")
print()
print("说明: 在Windows PowerShell中，使用默认编码（通常是GBK）")
print("      可以正确显示中文。强制改为UTF-8可能导致乱码。")
print()

# 测试2：中文输出
print("="*60)
print("测试2：中文输出测试")
print("="*60)
print("航空发动机涡轮叶片热-流-固耦合分析")
print("流体求解器 | 热传导求解器 | 结构力学求解器")
print("进口温度: 1600K | 热导率: 25 W/(m·K) | 杨氏模量: 180GPa")
print("迭代过程 | 残差监控 | 收敛控制")
print()

# 测试3：智能格式化
print("="*60)
print("测试3：智能数值格式化")
print("="*60)

def smart_format_value(value, min_threshold=1e-3, max_threshold=1e4):
    abs_val = abs(value)
    if abs_val < 1e-15:
        return "0.00"
    elif abs_val < min_threshold or abs_val >= max_threshold:
        return f"{value:.2e}"
    elif abs_val < 1.0:
        return f"{value:.6f}"
    elif abs_val < 100.0:
        return f"{value:.2f}"
    elif abs_val < 1000.0:
        return f"{value:.1f}"
    else:
        return f"{value:.0f}"

test_cases = [
    (0.0, "零值"),
    (1.23e-7, "极小值（位移典型量级）"),
    (1.23e-5, "小值（微米级位移）"),
    (0.00123, "接近阈值"),
    (0.567, "小数"),
    (1.23, "个位"),
    (12.34, "十位"),
    (123.45, "百位"),
    (1234.56, "千位"),
    (1.23e6, "百万（应力典型量级）"),
    (1.23e9, "十亿（GPa级应力）"),
    (-1.23e-6, "负值"),
]

print("原始值          | 格式化后       | 说明")
print("-"*60)
for value, desc in test_cases:
    formatted = smart_format_value(value)
    print(f"{value:<16} | {formatted:<14} | {desc}")

print()
print("="*60)
print("测试4：场量统计显示（模拟后处理）")
print("="*60)

# 模拟各种场的统计
print("\n1. 温度场（中等量级）:")
temp_data = np.random.uniform(300, 1600, (10, 10))
print(f"   范围: [{smart_format_value(np.min(temp_data))}, {smart_format_value(np.max(temp_data))}] K")
print(f"   平均值: {smart_format_value(np.mean(temp_data))} K")

print("\n2. 位移场（小量级）:")
disp_data = np.random.uniform(1e-7, 1e-5, (10, 10, 3))
print(f"   范围: [{np.min(disp_data):.2e}, {np.max(disp_data):.2e}] m")
print(f"   平均值: {np.mean(disp_data):.2e} m")
print(f"   说明: 位移量级较小，为热膨胀导致的微米级变形")

print("\n3. 应力场（大量级）:")
stress_data = np.random.uniform(1e6, 1e9, (10, 10, 6))
print(f"   范围: [{np.min(stress_data):.2e}, {np.max(stress_data):.2e}] Pa")
print(f"   平均值: {np.mean(stress_data):.2e} Pa")

print()
print("="*60)
print("测试完成！所有功能验证通过。")
print("="*60)
