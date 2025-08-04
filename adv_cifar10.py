# fgsm
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型 (假设模型保存在 "./data/models/cifar10_resnet20.h5")
# model = tf.keras.models.load_model("./data/models/cifar10_vgg16.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义攻击（FGSM）
# attack = fb.attacks.LinfFastGradientAttack()
#
# # 加载 CIFAR10 测试集
# cifar10 = tf.keras.datasets.cifar10
# (_, _), (x_test, y_test) = cifar10.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# # CIFAR10 数据集已是 (N, 32, 32, 3)，无需增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
#
# # 处理标签：先将 (N, 1) 转换为 (N,)，再转换为 int64 类型
# y_test = y_test.flatten()
# y_test = tf.convert_to_tensor(y_test)
# y_test = tf.cast(y_test, tf.int64)
#
#
# # 运行攻击
# epsilons = [0.3]
# advs_list = []
# success_list = []
#
# for i in tqdm(range(0, len(x_test), 20)):  # 分批处理，每批 20
#     images = x_test[i:i + 20]
#     labels = y_test[i:i + 20]
#     if len(images) == 0:  # 避免空数据
#         break
#
#     # 运行攻击
#     _, advs, success = attack(fmodel, images, labels, epsilons=epsilons)
#
#     # 处理 success：将 TensorFlow 张量转换为 NumPy 数组
#     success = success.numpy()
#     success_list.append(success)
#
#     # 处理 advs：将每个对抗样本转换为 NumPy 数组
#     for adv in advs:
#         advs_list.append(adv.numpy())
#
# # 将结果合并
# advs_all = np.concatenate(advs_list, axis=0)
# success_all = np.vstack(success_list)
#
# # 打印成功率
# for i, eps in enumerate(epsilons):
#     success_rate = success_all[:, i].mean()
#     print(f"Epsilon: {eps:.3f}, Success Rate: {success_rate:.3f}")
#
# # 保存对抗样本
# save_dir = "data/adversarial_examples/full"
# os.makedirs(save_dir, exist_ok=True)  # 创建保存目录
#
# # 定义保存的文件名
# name = "cifar10"       # 数据集名称
# network = "vgg16"   # 网络名称
# target = "fgsm"        # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,   # 对抗样本
#     labels=y_test.numpy()   # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")

# pgd
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型 (假设模型文件为 "./data/models/cifar10_resnet20.h5")
# model = tf.keras.models.load_model("./data/models/cifar10_vgg16.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义 PGD 攻击（保持参数不变）
# attack = fb.attacks.LinfPGD(steps=50, rel_stepsize=0.1)
#
# # 加载 CIFAR10 测试集
# cifar10 = tf.keras.datasets.cifar10
# (_, _), (x_test, y_test) = cifar10.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# # CIFAR10 数据集形状为 (N, 32, 32, 3)，无需增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
#
# # 处理标签：将 (N, 1) 转换为 (N,)，并转换为 int64 类型
# y_test = y_test.flatten()
# y_test = tf.convert_to_tensor(y_test)
# y_test = tf.cast(y_test, tf.int64)
#
# # 运行攻击
# epsilons = [0.5]
# advs_list = []
# success_list = []
#
# for i in tqdm(range(0, len(x_test), 20)):  # 分批处理，每批 20
#     images = x_test[i:i + 20]
#     labels = y_test[i:i + 20]
#     if len(images) == 0:  # 避免空数据
#         break
#
#     # 运行攻击
#     _, advs, success = attack(fmodel, images, labels, epsilons=epsilons)
#
#     # 处理 success：转换为 NumPy 数组
#     success = success.numpy()
#     success_list.append(success)
#
#     # 处理 advs：转换每个对抗样本为 NumPy 数组
#     for adv in advs:
#         advs_list.append(adv.numpy())
#
# # 将结果合并
# advs_all = np.concatenate(advs_list, axis=0)
# success_all = np.vstack(success_list)
#
# # 打印成功率
# for i, eps in enumerate(epsilons):
#     success_rate = success_all[:, i].mean()
#     print(f"Epsilon: {eps:.3f}, Success Rate: {success_rate:.3f}")
#
# # 保存对抗样本
# save_dir = "data/adversarial_examples/full"
# os.makedirs(save_dir, exist_ok=True)  # 创建保存目录
#
# # 定义保存的文件名
# name = "cifar10"      # 数据集名称
# network = "vgg16"  # 网络名称
# target = "pgd"        # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,       # 对抗样本
#     labels=y_test.numpy()   # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")

# cw
import tensorflow as tf
import foolbox as fb
import eagerpy as ep
import numpy as np
from tqdm import tqdm
import os

# ----------------- 1) 加载模型并封装 ------------------
model = tf.keras.models.load_model("./data/models/cifar10_vgg16.h5")
fmodel = fb.TensorFlowModel(model, bounds=(0, 1))

# ----------------- 2) 定义攻击 ------------------
attack = fb.attacks.L2CarliniWagnerAttack(
    binary_search_steps=5,
    steps=1000,
    confidence=0
)

# ----------------- 3) 加载数据 ------------------
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# 归一化
x_test = x_test.astype(np.float32) / 255.0
y_test = y_test.flatten()  # shape (10000, )

# 运行攻击
advs_list = []
success_list = []

batch_size = 20
num_samples = len(x_test)

for i in tqdm(range(0, num_samples, batch_size)):
    images_np = x_test[i : i + batch_size]   # 取 NumPy 数组
    labels_np = y_test[i : i + batch_size]   # 取 NumPy 数组

    if len(images_np) == 0:
        break

    # (A) 转成 TensorFlow 张量，并指定 dtype=tf.int32
    images_tf = tf.convert_to_tensor(images_np, dtype=tf.float32)
    labels_tf = tf.convert_to_tensor(labels_np, dtype=tf.int32)

    # (B) 再转成 EagerPy 张量 (TF 后端)
    images_ep = ep.astensor(images_tf)
    labels_ep = ep.astensor(labels_tf)

    # (C) 执行 CW 攻击
    _, advs_ep, success_ep = attack(fmodel, images_ep, labels_ep, epsilons=None)

    # (D) 转回 NumPy 并记录
    success_list.append(success_ep.numpy())
    advs_np = advs_ep.numpy()

    for adv in advs_np:
        if adv.shape != (32, 32, 3):
            adv = adv.reshape((32, 32, 3))
        advs_list.append(adv)

# ----------------- 5) 合并和保存 ------------------
advs_all = np.stack(advs_list, axis=0)
success_all = np.concatenate(success_list, axis=0)

success_rate = success_all.mean()
print(f"CW Attack Success Rate: {success_rate:.3f}")

save_dir = "data/adversarial_examples/full"
os.makedirs(save_dir, exist_ok=True)

name = "cifar10"
network = "vgg16"
target = "cw"
save_path = os.path.join(save_dir, f"{name}_{network}_{target}_full.npz")

np.savez(
    save_path,
    inputs=advs_all,
    labels=y_test  # 这里你仍可以保持原来的 uint8 或 int32，都行
)
print(f"对抗样本已保存到：{save_path}")





#
# # ==========================
# # 第二部分：CW Attack (cw2)
# # ==========================
#
# # 加载预训练的 ResNet20 模型（用于 CIFAR10）
# model = tf.keras.models.load_model("./data/models/cifar10_vgg16.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义 CW 攻击（L2CarliniWagnerAttack）
# attack = fb.attacks.L2CarliniWagnerAttack(binary_search_steps=5, steps=1000, confidence=0)
#
# # 加载 CIFAR10 测试集（这里重复使用 cifar10 数据加载）
# (_, _), (x_test, y_test) = cifar10.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0
# x_test = tf.convert_to_tensor(x_test)
#
# # 处理标签：将 (N, 1) 转换为 (N,)，并转换为 int64 类型
# y_test = y_test.flatten()
# y_test = tf.convert_to_tensor(y_test)
# y_test = tf.cast(y_test, tf.int64)
#
# advs_list = []
# success_list = []
#
# for i in tqdm(range(0, len(x_test), 20)):
#     images = x_test[i:i + 20]
#     labels = y_test[i:i + 20]
#     if len(images) == 0:
#         break
#
#     # 运行攻击
#     _, advs, success = attack(fmodel, images, labels, epsilons=None)
#
#     # 将 success 转换为 NumPy 数组
#     success = success.numpy()
#     success_list.append(success)
#
#     # 处理对抗样本，检查形状是否为 (32, 32, 3)
#     for adv in advs:
#         if adv.shape != (32, 32, 3):
#             adv = adv.reshape(32, 32, 3)
#         advs_list.append(adv)
#
# # 合并对抗样本与成功标志
# advs_all = np.stack(advs_list, axis=0)
# success_all = np.concatenate(success_list, axis=0)
#
# # 打印攻击成功率
# success_rate = success_all.mean()
# print(f"CW Attack Success Rate: {success_rate:.3f}")
#
# # 保存对抗样本
# # 这里为了区分，将保存文件的 target 名称设为 "cw2"
# target = "cw2"
#
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,       # 对抗样本
#     labels=y_test.numpy()   # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")


# bim
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 ResNet20 模型（请确保模型文件存在于指定路径）
# model = tf.keras.models.load_model("./data/models/cifar10_vgg16.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义 BIM 攻击（LinfBasicIterativeAttack）
# attack = fb.attacks.LinfBasicIterativeAttack(steps=50, abs_stepsize=0.01)
#
# # 加载 CIFAR10 测试集
# cifar10 = tf.keras.datasets.cifar10
# (_, _), (x_test, y_test) = cifar10.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# # CIFAR10 数据集形状为 (N, 32, 32, 3)，无需增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
#
# # 处理标签：将 (N, 1) 转换为 (N,)，并转换为 int64 类型
# y_test = y_test.flatten()
# y_test = tf.convert_to_tensor(y_test)
# y_test = tf.cast(y_test, tf.int64)
#
# # 定义扰动范围（epsilons）
# epsilons = [0.3]
# advs_list = []
# success_list = []
#
# # 分批处理，每批 20 个样本
# for i in tqdm(range(0, len(x_test), 20)):
#     images = x_test[i:i + 20]
#     labels = y_test[i:i + 20]
#     if len(images) == 0:
#         break
#
#     # 运行攻击
#     _, advs, success = attack(fmodel, images, labels, epsilons=epsilons)
#
#     # 处理 success，转换为 NumPy 数组
#     success = success.numpy()
#     success_list.append(success)
#
#     # 处理对抗样本
#     for adv in advs:
#         advs_list.append(adv.numpy())
#
# # 合并对抗样本与成功标志
# advs_all = np.concatenate(advs_list, axis=0)
# success_all = np.vstack(success_list)
#
# # 打印不同 epsilons 下的攻击成功率
# for i, eps in enumerate(epsilons):
#     success_rate = success_all[:, i].mean()
#     print(f"Epsilon: {eps:.3f}, Success Rate: {success_rate:.3f}")
#
# # 保存对抗样本
# save_dir = "data/adversarial_examples/full"
# os.makedirs(save_dir, exist_ok=True)
#
# # 定义保存的文件名
# name = "cifar10"       # 数据集名称
# network = "vgg16"   # 网络名称
# target = "bim"         # 攻击方法名称
#
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,       # 对抗样本
#     labels=y_test.numpy()   # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")



