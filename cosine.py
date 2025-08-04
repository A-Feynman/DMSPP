import os
import time
import numpy as np  # 导入NumPy库，用于数值计算
import argparse  # 导入argparse库，用于解析命令行参数

import tools.data_utils as DataUtils  # 导入自定义的数据工具模块
import tools.model_utils as ModelUtils  # 导入自定义的模型工具模块

# 创建命令行参数解析器
parser = argparse.ArgumentParser()
# 添加数据集参数，默认值为"mnist"
parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="cifar10")
# parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="mnist")
# 添加网络模型参数，默认值为"lenet5"
parser.add_argument("--network", "-n", help="Network", type=str, default="resnet20")
# parser.add_argument("--network", "-n", help="Network", type=str, default="vgg16")
# parser.add_argument("--network", "-n", help="Network", type=str, default="lenet5")
# 解析命令行参数
args = parser.parse_args()
# 获取数据集名称
dataset = args.dataset
# 获取网络模型名称
network = args.network
start_time = time.time()
for target in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
    print(target)
    # 获取测试数据和标签
    x_test, y_test = DataUtils.get_candidate_general(target=target, name=dataset, network=network)
    # 加载预训练模型
    model = ModelUtils.load_model(network=network, dataset=dataset)
    # 使用模型对测试数据进行预测，并获取预测结果的类别（最大概率对应的索引）
    softmax_matrix = model.predict(x_test, verbose=0)
    softmax_matrix = np.array(softmax_matrix)
    # 打印预测结果的形状
    print(softmax_matrix.shape)
    # 加载经过微调的预测数据

    trans_matrix = np.load(f'finetuned_prediction/{dataset}_{network}/prediction_trans_nature.npy')
    # 加载概率分布矩阵
    substitute = np.load("substitute.npy")
    # 加载替代索引数组，用于对抗攻击类型

    if target in ['cw', 'bim', 'fgsm', 'pgd']:
        adv_trans_matrix = np.load(f'finetuned_prediction/{dataset}_{network}/prediction_trans_{target}.npy')
        # 加载对应对抗攻击目标的概率分布矩阵
        trans_matrix[substitute] = adv_trans_matrix[substitute]
    trans_matrix = np.array(trans_matrix)
    print(trans_matrix.shape)
    # 计算每行的余弦距离
    dot_products = np.sum(trans_matrix * softmax_matrix, axis=1)
    norms = np.linalg.norm(trans_matrix, axis=1) * np.linalg.norm(softmax_matrix, axis=1)
    cosine_sim = dot_products / (norms + 1e-9)
    cosine_distance = 1 - cosine_sim
    # 保留20位小数

    cosine_distances = cosine_distance.astype(np.float64)
    cosine_distances = cosine_distances.reshape(-1, 1)
    print(cosine_distances.shape)
    save_path = f"cosine/{dataset}_{network}"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save_file = os.path.join(save_path, f'cosine_{target}.npy')
    np.save(save_file, cosine_distances)
end_time = time.time()
print(f"代码运行时间: {end_time - start_time:.6f} 秒")
