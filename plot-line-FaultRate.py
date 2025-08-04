import matplotlib.pyplot as plt
import numpy as np

import pandas as pd

plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus'] = False
dms_500 = []
deepgini_500 = []
My_method_500 = []
# 读取CSV文件，注意首列是行标签
for i in ['lenet5', 'lenet4', 'lenet1']:
    df = pd.read_csv(f'results_1/fault/mnist_{i}/mnist_{i}_fault.csv',
                     index_col=0)  # index_col=0表示第一列为行索引
    df0 = df['500'][0]
    df1 = df['500'][1]
    df2 = df['500'][2]
    df3 = df['500'][3]
    df4 = df['500'][4]
    My_method_500.append(df0)
    My_method_500.append(df1)
    My_method_500.append(df2)
    My_method_500.append(df3)
    My_method_500.append(df4)
    for j in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
        df = pd.read_csv(f'results_2/fault/mnist_{i}/mnist_{i}_{j}_fault.csv',
                         index_col=0)  # index_col=0表示第一列为行索引
        df0 = df['500'][0]
        df2 = df['500'][2]
        deepgini_500.append(df0)
        dms_500.append(df2)
for i in ['resnet20', 'vgg16']:
    df = pd.read_csv(f'results_1/fault/cifar10_{i}/cifar10_{i}_fault.csv',
                     index_col=0)  # index_col=0表示第一列为行索引
    df0 = df['500'][0]
    df1 = df['500'][1]
    df2 = df['500'][2]
    df3 = df['500'][3]
    df4 = df['500'][4]
    My_method_500.append(df0)
    My_method_500.append(df1)
    My_method_500.append(df2)
    My_method_500.append(df3)
    My_method_500.append(df4)
    for j in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
        df = pd.read_csv(f'results_2/fault/cifar10_{i}/cifar10_{i}_{j}_fault.csv',
                         index_col=0)  # index_col=0表示第一列为行索引
        df0 = df['500'][0]
        df2 = df['500'][2]
        deepgini_500.append(df0)
        dms_500.append(df2)

# X轴标签
x_labels = [
    "mnist-lenet5-nature", "mnist-lenet5-fgsm", "mnist-lenet5-cw", "mnist-lenet5-bim", "mnist-lenet5-pgd",
    "mnist-lenet4-nature", "mnist-lenet4-fgsm", "mnist-lenet4-cw", "mnist-lenet4-bim", "mnist-lenet4-pgd",
    "mnist-lenet1-nature", "mnist-lenet1-fgsm", "mnist-lenet1-cw", "mnist-lenet1-bim", "mnist-lenet1-pgd",
    "cifar10-resnet20-nature", "cifar10-resnet20-fgsm", "cifar10-resnet20-cw", "cifar10-resnet20-bim", "cifar10-resnet20-pgd",
    "cifar10-vgg16-nature", "cifar10-vgg16-fgsm", "cifar10-vgg16-cw", "cifar10-vgg16-bim", "cifar10-vgg16-pgd"
]

# 确保数据长度一致
assert len(dms_500) == 25, f"DMS has {len(dms_500)} items, expected 25"
assert len(deepgini_500) == 25, f"DeepGini has {len(deepgini_500)} items, expected 25"
assert len(My_method_500) == 25, f"GATCS has {len(My_method_500)} items, expected 25"
assert len(x_labels) == 25, f"x_labels has {len(x_labels)} items, expected 25"

# 绘制折线图
plt.figure(figsize=(16, 8))

# GATCS（红色实线，突出显示）
plt.plot(x_labels, My_method_500, marker='o', label='500-My_method', color='red', linestyle='-', linewidth=3,
         markersize=8)

# DMS（蓝色虚线）
plt.plot(x_labels, dms_500, marker='s', label='500-DMS', color='blue', linestyle='--', linewidth=2, markersize=6)

# DeepGini（绿色虚线）
plt.plot(x_labels, deepgini_500, marker='^', label='500-DeepGini', color='green', linestyle='--', linewidth=2,
         markersize=6)

# 图表装饰
plt.title("选择500个测试用例三种方法效果对比",fontsize=16, pad=20, weight='bold')
plt.xlabel("候选集", fontsize=14)
plt.ylabel("FaultRate(%)", fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(np.arange(0, 101, 10), fontsize=10)
plt.legend(fontsize=12, loc='upper right', framealpha=0.9)
plt.grid(True, linestyle='--', alpha=0.4)

# 调整布局并显示
plt.tight_layout()
plt.savefig("500-Method Comparison.png", dpi=300, bbox_inches='tight')  # 保存高清图
plt.show()

My_method_500 = np.array(My_method_500)
dms_500 = np.array(dms_500)
deepgini_500 = np.array(deepgini_500)
Improve1_500 = np.mean(My_method_500 - dms_500)
Improve2_500 = np.mean(My_method_500 - deepgini_500)
print('500 Average Improve My_method_500-dms_500:', np.round(Improve1_500, 2))
print('500 Average Improve My_method_500-deepgini_500:', np.round(Improve2_500, 2))


# Data
dms_1000 = []
deepgini_1000 = []
My_method_1000 = []
# 读取CSV文件，注意首列是行标签
for i in ['lenet5', 'lenet4', 'lenet1']:
    df = pd.read_csv(f'results_1/fault/mnist_{i}/mnist_{i}_fault.csv',
                     index_col=0)  # index_col=0表示第一列为行索引
    df0 = df['1000'][0]
    df1 = df['1000'][1]
    df2 = df['1000'][2]
    df3 = df['1000'][3]
    df4 = df['1000'][4]
    My_method_1000.append(df0)
    My_method_1000.append(df1)
    My_method_1000.append(df2)
    My_method_1000.append(df3)
    My_method_1000.append(df4)
    for j in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
        df = pd.read_csv(f'results_2/fault/mnist_{i}/mnist_{i}_{j}_fault.csv',
                         index_col=0)  # index_col=0表示第一列为行索引
        df0 = df['1000'][0]
        df2 = df['1000'][2]
        deepgini_1000.append(df0)
        dms_1000.append(df2)
for i in ['resnet20', 'vgg16']:
    df = pd.read_csv(f'results_1/fault/cifar10_{i}/cifar10_{i}_fault.csv',
                     index_col=0)  # index_col=0表示第一列为行索引
    df0 = df['1000'][0]
    df1 = df['1000'][1]
    df2 = df['1000'][2]
    df3 = df['1000'][3]
    df4 = df['1000'][4]
    My_method_1000.append(df0)
    My_method_1000.append(df1)
    My_method_1000.append(df2)
    My_method_1000.append(df3)
    My_method_1000.append(df4)
    for j in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
        df = pd.read_csv(f'results_2/fault/cifar10_{i}/cifar10_{i}_{j}_fault.csv',
                         index_col=0)  # index_col=0表示第一列为行索引
        df0 = df['1000'][0]
        df2 = df['1000'][2]
        deepgini_1000.append(df0)
        dms_1000.append(df2)


# X-axis labels
x_labels = [
    "mnist-lenet5-nature", "mnist-lenet5-fgsm", "mnist-lenet5-cw", "mnist-lenet5-bim", "mnist-lenet5-pgd",
    "mnist-lenet4-nature", "mnist-lenet4-fgsm", "mnist-lenet4-cw", "mnist-lenet4-bim", "mnist-lenet4-pgd",
    "mnist-lenet1-nature", "mnist-lenet1-fgsm", "mnist-lenet1-cw", "mnist-lenet1-bim", "mnist-lenet1-pgd",
    "cifar10-resnet20-nature", "cifar10-resnet20-fgsm", "cifar10-resnet20-cw", "cifar10-resnet20-bim", "cifar10-resnet20-pgd",
    "cifar10-vgg16-nature", "cifar10-vgg16-fgsm", "cifar10-vgg16-cw", "cifar10-vgg16-bim", "cifar10-vgg16-pgd"
]

# Validation
assert len(dms_1000) == 25, "DMS data length mismatch"
assert len(deepgini_1000) == 25, "DeepGini data length mismatch"
assert len(My_method_1000) == 25, "GATCS data length mismatch"

# Plot configuration
plt.figure(figsize=(16, 8))

# Plot lines
plt.plot(x_labels, My_method_1000, marker='o', label='1000-My_method',
         color='red', linestyle='-', linewidth=3, markersize=8)
plt.plot(x_labels, dms_1000, marker='s', label='1000-DMS',
         color='blue', linestyle='--', linewidth=2, markersize=6)
plt.plot(x_labels, deepgini_1000, marker='^', label='1000-DeepGini',
         color='green', linestyle='--', linewidth=2, markersize=6)

# Chart decoration
plt.title("选择1000个测试用例三种方法效果对比",
          fontsize=16, pad=20, weight='bold')
plt.xlabel("候选集", fontsize=14, labelpad=10)
plt.ylabel("FaultRate(%)", fontsize=14, labelpad=10)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(np.arange(0, 101, 10), fontsize=10)
plt.ylim(0, 105)  # Add headroom for markers

# Legend and grid
plt.legend(fontsize=12, loc='upper right', framealpha=0.9)
plt.grid(True, linestyle='--', alpha=0.3)

# Adjust layout and save
plt.tight_layout()
plt.savefig("1000-Method Comparison.png", dpi=300, bbox_inches='tight')
plt.show()

My_method_1000 = np.array(My_method_1000)
dms_1000 = np.array(dms_1000)
deepgini_1000 = np.array(deepgini_1000)
Improve1_1000 = np.mean(My_method_1000 - dms_1000)
Improve2_1000 = np.mean(My_method_1000 - deepgini_1000)
print('1000 Average Improve My_method_1000-dms_1000:', np.round(Improve1_1000, 2))
print('1000 Average Improve My_method_1000-deepgini_1000:', np.round(Improve2_1000, 2))