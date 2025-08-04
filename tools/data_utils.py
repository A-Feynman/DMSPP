import sys

from keras.datasets import mnist, cifar10, cifar100
from keras.applications.imagenet_utils import preprocess_input
import numpy as np
import keras
import random
import os
import pickle


def get_clean_general(name, network, shape):
    if name == "mnist":
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        # only used for mnist;
        # y_test = np.expand_dims(y_test, axis=1)
    elif name == "cifar10":
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    elif name == "cifar100":
        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
    else:
        raise Exception(f"No such dataset info:{name}")
    #  如果数据集为mnist或者cifar10以及cifar100则加载数据集并保留训练集和测试集，否则提示没有相关数据集
    # print(np.min(x_test),np.max(x_test))
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    #  因为图像的像素值是0到255表示RGB颜色，将变量从uint8变为float32方便精准运算
    #  再除以255.0则是将[0,255]范围缩放到[0.0,1.0]的范围内，实现归一化

    if name == 'cifar100' or (name == 'cifar10' and network == 'resnet20'):
        x_train_mean0 = np.mean(x_train[..., 0])  # 红色通道均值
        x_train_mean1 = np.mean(x_train[..., 1])  # 绿色通道均值
        x_train_mean2 = np.mean(x_train[..., 2])  # 蓝色通道均值

        # print(x_train_mean0,x_train_mean1,x_train_mean2)
        x_train[..., 0] -= x_train_mean0
        x_train[..., 1] -= x_train_mean1
        x_train[..., 2] -= x_train_mean2

        x_test[..., 0] -= x_train_mean0
        x_test[..., 1] -= x_train_mean1
        x_test[..., 2] -= x_train_mean2
    #   对cifar100或cifar10并且网络模型为resnet20的数据集进行额外处理，计算每个通道的均值，并对每个通道进行零均值化（减去通道均值）

    x_test = x_test.reshape(shape)
    #   根据输入的shape参数调整数据集的形状
    return x_test, np.squeeze(y_test)


def get_train_general(name, network, shape):
    if name == "mnist":
        (x_train, y_train), (_, _) = mnist.load_data()
    elif name == "cifar10":
        (x_train, y_train), (_, _) = cifar10.load_data()
    else:
        raise Exception(f"No such dataset info:{name}")
    #  如果数据集为mnist或者cifar10则加载数据集并保留训练集，否则提示没有相关数据集

    x_train = x_train.astype('float32') / 255.0
    #  因为图像的像素值是0到255表示RGB颜色，将变量从uint8变为float32方便精准运算
    #  再除以255.0则是将[0,255]范围缩放到[0.0,1.0]的范围内，实现归一化

    if name == 'cifar100' or (name == 'cifar10' and network == 'resnet20'):
        x_train_mean0 = np.mean(x_train[..., 0])  # 红色通道均值
        x_train_mean1 = np.mean(x_train[..., 1])  # 绿色通道均值
        x_train_mean2 = np.mean(x_train[..., 2])  # 蓝色通道均值

        x_train[..., 0] -= x_train_mean0
        x_train[..., 1] -= x_train_mean1
        x_train[..., 2] -= x_train_mean2
    #   对cifar100或cifar10并且网络模型为resnet20的数据集进行额外处理，计算每个通道的均值，并对每个通道进行零均值化（减去通道均值）

    x_train = x_train.reshape(shape)
    #   根据输入的shape参数调整数据集的形状

    y_train = keras.utils.to_categorical(y_train, num_classes=get_numclasses(name))
    #   将标签数据转换为one-hot编码格式，one-hot 编码是一种将类别标签转换为二进制向量的方法。
    #   对于类别 3（假设总类别数为 10），其 one-hot 编码为：[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    return x_train, y_train


def get_adv_general(target, name, network):
    data_dict = np.load(os.path.join(f"data/adversarial_examples/full/{name}_{network}",
                                     f"{name}_{network}_{target}_full.npz"))
    inputs, labels = data_dict['inputs'], data_dict['labels']
    # 构建文件路径，加载包含对抗样本数据的 npz 文件，从加载的 npz 文件中提取输入数据（对抗样本）和标签数据

    return inputs, labels


def get_candidate_general(target, name, network):
    shape = dataset_shape(name=name)
    # 根据数据集获取数据形状
    candidate_x, candidate_y = get_clean_general(name, network, shape)
    print(np.array(candidate_x).shape)
    # 获取测试集的数据部分和标签部分
    substitute = np.load("substitute.npy")
    # 加载替代样本的索引（substitute.npy 是一个包含索引的 NumPy 数组）
    if target in ['cw', 'bim', 'fgsm', 'pgd']:
        adv_x, adv_y = get_adv_general(target, name, network)
        print(np.array(adv_x).shape)
        candidate_x[substitute], candidate_y[substitute] = adv_x[substitute], adv_y[substitute]
    # 如果目标是对抗攻击样本，获取对抗样本数据部分和标签部分，并根据代替样本中的索引将自然样本中的数据部分和标签部分与对抗样本进行替换
    return candidate_x, candidate_y


def get_finetune_info(target, name, network):
    finetune_matrix = np.load(f'finetuned_prediction/{name}_{network}/prediction_nature.npy').T
    # 加载变异矩阵并转置
    trans_matrix = np.load(f'finetuned_prediction/{name}_{network}/prediction_trans_nature.npy')
    # 加载概率分布矩阵
    substitute = np.load("substitute.npy")
    # 加载替代索引数组，用于对抗攻击类型

    if target in ['cw', 'bim', 'fgsm', 'pgd']:
        adv_finetune_matrix = np.load(f'finetuned_prediction/{name}_{network}/prediction_{target}.npy').T
        # 加载对应对抗攻击目标的变异矩阵，并进行转置
        adv_trans_matrix = np.load(f'finetuned_prediction/{name}_{network}/prediction_trans_{target}.npy')
        # 加载对应对抗攻击目标的概率分布矩阵
        finetune_matrix[substitute], trans_matrix[substitute] = adv_finetune_matrix[substitute], adv_trans_matrix[
            substitute]
        # 使用 substitute 数组替换对抗攻击目标变异矩阵和概率分布矩阵中的指定位置
        # substitute 数组通常是一些索引，用来更新矩阵中特定位置的值
    killNum = np.sum(finetune_matrix, axis=1)
    # 计算转置变异矩阵每一行的预测错误个数的总和吗，添加到killum中
    finetune_predict_all = np.argmax(trans_matrix, axis=1)
    # 选择概率分布矩阵中每行中概率最大数的索引值，添加到finetune_predict_all中
    return killNum, finetune_predict_all


def dataset_shape(name):
    dataset_name_dict = {
        'mnist': [-1, 28, 28, 1],
        'cifar10': [-1, 32, 32, 3],
    }
    #  根据输入的数据集参数返回对应数据集的形状
    return dataset_name_dict[name]


def get_numclasses(name):
    if name in ['mnist', 'cifar10']:
        return 10
    else:
        print(f"No num classes for {name}")
        return None


# 混洗数据
def shuffle_data(X, Y, seed=None):
    if len(X) != len(Y):
        raise ValueError("size X not eq Y")
    np.random.seed(seed)
    shuffle_indices = np.random.permutation(np.arange(len(X)))
    X, Y = X[shuffle_indices], Y[shuffle_indices]
    return X, Y


def shuffle_data3(X, Y, Z, seed=None):
    if len(X) != len(Y):
        raise ValueError("size X not eq Y")
    np.random.seed(seed)
    shuffle_indices = np.random.permutation(np.arange(len(X)))
    X, Y, Z = X[shuffle_indices], Y[shuffle_indices], Z[shuffle_indices]
    return X, Y, Z
