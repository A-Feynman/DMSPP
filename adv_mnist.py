###PGD
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型
# model = tf.keras.models.load_model("./data/models/mnist_lenet5.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义攻击
# attack = fb.attacks.LinfPGD(steps=50, rel_stepsize=0.1)
#
# # 加载 MNIST 测试集
# mnist = tf.keras.datasets.mnist
# (_, _), (x_test, y_test) = mnist.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# x_test = np.expand_dims(x_test, axis=-1)  # 增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
# y_test = tf.keras.utils.to_categorical(y_test, 10)  # 转换为 one-hot 编码
# y_test = np.argmax(y_test, axis=1)  # 转换为类别索引
# y_test = tf.convert_to_tensor(y_test)  # 转换为 TensorFlow 张量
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
#     # 处理 success
#     success = success.numpy()  # 将 TensorFlow 张量转换为 NumPy 数组
#     success_list.append(success)
#
#     # 处理 advs
#     for adv in advs:
#         advs_list.append(adv.numpy())  # 将每个对抗样本转换为 NumPy 数组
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
# name = "mnist"  # 数据集名称
# network = "lenet5"  # 网络名称
# target = "pgd"  # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,  # 对抗样本
#     labels=y_test.numpy()  # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")

#FGSM
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型
# model = tf.keras.models.load_model("./data/models/mnist_lenet5.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义攻击
# attack = fb.attacks.LinfFastGradientAttack()  # 使用 FGSM 攻击
#
# # 加载 MNIST 测试集
# mnist = tf.keras.datasets.mnist
# (_, _), (x_test, y_test) = mnist.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# x_test = np.expand_dims(x_test, axis=-1)  # 增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
# y_test = tf.keras.utils.to_categorical(y_test, 10)  # 转换为 one-hot 编码
# y_test = np.argmax(y_test, axis=1)  # 转换为类别索引
# y_test = tf.convert_to_tensor(y_test)  # 转换为 TensorFlow 张量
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
#     # 处理 success
#     success = success.numpy()  # 将 TensorFlow 张量转换为 NumPy 数组
#     success_list.append(success)
#
#     # 处理 advs
#     for adv in advs:
#         advs_list.append(adv.numpy())  # 将每个对抗样本转换为 NumPy 数组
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
# name = "mnist"  # 数据集名称
# network = "lenet5"  # 网络名称
# target = "fgsm"  # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,  # 对抗样本
#     labels=y_test.numpy()  # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")

#
# #cw
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型
# model = tf.keras.models.load_model("./data/models/mnist_lenet1.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义攻击
# attack = fb.attacks.L2CarliniWagnerAttack(binary_search_steps=5, steps=1000, confidence=0)  # 使用 CW 攻击
#
# # 加载 MNIST 测试集
# mnist = tf.keras.datasets.mnist
# (_, _), (x_test, y_test) = mnist.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# x_test = np.expand_dims(x_test, axis=-1)  # 增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
# y_test = tf.keras.utils.to_categorical(y_test, 10)  # 转换为 one-hot 编码
# y_test = np.argmax(y_test, axis=1)  # 转换为类别索引
# y_test = tf.convert_to_tensor(y_test)  # 转换为 TensorFlow 张量
#
# # 运行攻击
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
#     _, advs, success = attack(fmodel, images, labels, epsilons=None)  # 添加 epsilons 参数
#
#     # 处理 success
#     success = success.numpy()  # 将 TensorFlow 张量转换为 NumPy 数组
#     success_list.append(success)
#
#     # 处理 advs
#     for adv in advs:
#         advs_list.append(adv.numpy())  # 将每个对抗样本转换为 NumPy 数组
#
# # 将结果合并
# advs_all = np.concatenate(advs_list, axis=0)
# success_all = np.concatenate(success_list, axis=0)
#
# # 打印成功率
# success_rate = success_all.mean()
# print(f"CW Attack Success Rate: {success_rate:.3f}")
#
# # 保存对抗样本
# save_dir = "data/adversarial_examples/full"
# os.makedirs(save_dir, exist_ok=True)  # 创建保存目录
#
# # 定义保存的文件名
# name = "mnist"  # 数据集名称
# network = "lenet1"  # 网络名称
# target = "cw"  # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,  # 对抗样本
#     labels=y_test.numpy()  # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")
#
# # cw2
import tensorflow as tf
import foolbox as fb
import numpy as np
from tqdm import tqdm
import os

# 加载预训练的 .h5 模型
model = tf.keras.models.load_model("./data/models/mnist_lenet5.h5")

# 创建 Foolbox 模型包装器
fmodel = fb.TensorFlowModel(model, bounds=(0, 1))

# 定义攻击
attack = fb.attacks.L2CarliniWagnerAttack(binary_search_steps=5, steps=1000, confidence=0)  # 使用 CW 攻击

# 加载 MNIST 测试集
mnist = tf.keras.datasets.mnist
(_, _), (x_test, y_test) = mnist.load_data()

# 数据预处理
x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
x_test = np.expand_dims(x_test, axis=-1)  # 增加通道维度
x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
y_test = tf.keras.utils.to_categorical(y_test, 10)  # 转换为 one-hot 编码
y_test = np.argmax(y_test, axis=1)  # 转换为类别索引
y_test = tf.convert_to_tensor(y_test)  # 转换为 TensorFlow 张量

# 运行攻击
advs_list = []
success_list = []

for i in tqdm(range(0, len(x_test), 20)):  # 分批处理，每批 20
    images = x_test[i:i + 20]
    labels = y_test[i:i + 20]
    if len(images) == 0:  # 避免空数据
        break

    # 运行攻击
    _, advs, success = attack(fmodel, images, labels, epsilons=None)  # 添加 epsilons 参数


    # 处理 success
    success = success.numpy()  # 将 TensorFlow 张量转换为 NumPy 数组
    success_list.append(success)

    # 处理 advs
    for adv in advs:
        if adv.shape != (28, 28, 1):  # 检查形状是否正确
            adv = adv.reshape(28, 28, 1)  # 调整为 (28, 28, 1)
        advs_list.append(adv)  # 直接添加 adv

# 将结果合并
advs_all = np.stack(advs_list, axis=0)  # 使用 stack 而不是 concatenate
success_all = np.concatenate(success_list, axis=0)  # 合并成功标志

# 打印成功率
success_rate = success_all.mean()
print(f"CW Attack Success Rate: {success_rate:.3f}")

# 保存对抗样本
save_dir = "data/adversarial_examples/full"
os.makedirs(save_dir, exist_ok=True)  # 创建保存目录

# 定义保存的文件名
name = "mnist"  # 数据集名称
network = "lenet5"  # 网络名称
target = "cw"  # 攻击方法名称

# 保存为 .npz 文件
np.savez(
    os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
    inputs=advs_all,  # 对抗样本
    labels=y_test.numpy()  # 原始标签
)

print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")


# bim
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型
# model = tf.keras.models.load_model("./data/models/mnist_lenet5.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))
#
# # 定义攻击
# attack = fb.attacks.LinfBasicIterativeAttack(steps=50, abs_stepsize=0.01)  # 使用 BIM 攻击
#
# # 加载 MNIST 测试集
# mnist = tf.keras.datasets.mnist
# (_, _), (x_test, y_test) = mnist.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# x_test = np.expand_dims(x_test, axis=-1)  # 增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
# y_test = tf.keras.utils.to_categorical(y_test, 10)  # 转换为 one-hot 编码
# y_test = np.argmax(y_test, axis=1)  # 转换为类别索引
# y_test = tf.convert_to_tensor(y_test)  # 转换为 TensorFlow 张量
#
# # 运行攻击
# epsilons = [0.3]  # 定义扰动范围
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
#     # 处理 success
#     success = success.numpy()  # 将 TensorFlow 张量转换为 NumPy 数组
#     success_list.append(success)
#
#     # 处理 advs
#     for adv in advs:
#         advs_list.append(adv.numpy())  # 将每个对抗样本转换为 NumPy 数组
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
# name = "mnist"  # 数据集名称
# network = "lenet5"  # 网络名称
# target = "bim"  # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,  # 对抗样本
#     labels=y_test.numpy()  # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")





# jsma（效果不怎么好）
# import tensorflow as tf
# import foolbox as fb
# import numpy as np
# from tqdm import tqdm
# import os
#
# # 加载预训练的 .h5 模型
# model = tf.keras.models.load_model("./data/models/mnist_lenet5.h5")
#
# # 创建 Foolbox 模型包装器
# fmodel = fb.TensorFlowModel(model, bounds=(0, 1))  # 使用新 API
#
# # 使用 L1BasicIterativeAttack，传入参数
# attack = fb.attacks.L1BasicIterativeAttack(
#     rel_stepsize=2.0,  # 相对步长
#     abs_stepsize=None,  # 不使用绝对步长
#     steps=200,  # 迭代次数
#     random_start=True  # 随机初始化
# )
#
# # 加载 MNIST 测试集
# mnist = tf.keras.datasets.mnist
# (_, _), (x_test, y_test) = mnist.load_data()
#
# # 数据预处理
# x_test = x_test.astype(np.float32) / 255.0  # 归一化到 [0, 1]
# x_test = np.expand_dims(x_test, axis=-1)  # 增加通道维度
# x_test = tf.convert_to_tensor(x_test)  # 转换为 TensorFlow 张量
# y_test = tf.keras.utils.to_categorical(y_test, 10)  # 转换为 one-hot 编码
# y_test = np.argmax(y_test, axis=1)  # 转换为类别索引
# y_test = tf.convert_to_tensor(y_test)  # 转换为 TensorFlow 张量
#
# # 运行攻击
# advs_list = []
# success_list = []
#
# for i in tqdm(range(0, len(x_test), 20)):  # 分批处理，每批 20
#     images = x_test[i:i + 20]
#     labels = y_test[i:i + 20]
#     if len(images) == 0:  # 避免空数据
#         break
#
#     # 运行攻击，传入 epsilons 参数
#     _, advs, success = attack(
#         fmodel,
#         images,
#         labels,
#         epsilons=3.0  # 扰动幅度
#     )
#
#     # 处理 success
#     success = success.numpy()  # 将 TensorFlow 张量转换为 NumPy 数组
#     success_list.append(success)
#
#     # 处理 advs
#     for adv in advs:
#         if adv.shape != (28, 28, 1):  # 检查形状是否正确
#             adv = adv.reshape(28, 28, 1)  # 调整为 (28, 28, 1)
#         advs_list.append(adv)  # 直接添加 adv
#
# # 将结果合并
# advs_all = np.stack(advs_list, axis=0)  # 使用 stack 而不是 concatenate
# success_all = np.concatenate(success_list, axis=0)  # 合并成功标志
#
# # 确保对抗样本形状为 (10000, 28, 28, 1)
# if advs_all.shape[0] != 10000:
#     raise ValueError(f"对抗样本形状不正确，期望 (10000, 28, 28, 1)，实际为 {advs_all.shape}")
#
# # 打印成功率
# success_rate = success_all.mean()
# print(f"L1BasicIterativeAttack Success Rate: {success_rate:.3f}")
#
# # 保存对抗样本
# save_dir = "data/adversarial_examples/full"
# os.makedirs(save_dir, exist_ok=True)  # 创建保存目录
#
# # 定义保存的文件名
# name = "mnist"  # 数据集名称
# network = "lenet5"  # 网络名称
# target = "l1bia"  # 攻击方法名称
#
# # 保存为 .npz 文件
# np.savez(
#     os.path.join(save_dir, f"{name}_{network}_{target}_full.npz"),
#     inputs=advs_all,  # 对抗样本
#     labels=y_test.numpy()  # 原始标签
# )
#
# print(f"对抗样本已保存到：{os.path.join(save_dir, f'{name}_{network}_{target}_full.npz')}")







