import keras
import os
import numpy as np
from tqdm import tqdm
import argparse
from tools.data_utils import get_train_general
from tools.model_utils import load_model
from tools.data_utils import dataset_shape

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", help="Dataset",
                        type=str, default="cifar10")
    parser.add_argument("--network", "-n", help="Network",
                        type=str, default="resnet20")
    args = parser.parse_args()
    dataset = args.dataset
    network = args.network
    # 定义命令行参数解析器，并设默认数据集为mnist，默认网络模型为lenet5，只有在命令行输入才会使用到上述代码

    model = load_model(dataset, network)
    shape = dataset_shape(name=dataset)
    x_train, y_train = get_train_general(dataset, network, shape)
    print(1)
    Y_train = np.argmax(y_train, axis=1)
    m = model.predict(x_train, verbose=0)
    print(2)
    y_predict = np.argmax(model.predict(x_train, verbose=0), axis=1)
    print(3)
    origin_acc = model.evaluate(x_train, y_train, verbose=0)[1]
    print(f"origin_acc : {origin_acc}")
    # 加载模型，得到相关数据集的形状，并获取训练集数据，并将标签数据从one-hot编码转为类别标签，之后对训练集进行预测得到的结果转换为类别标签
    # 最后计算模型在原始数据上的准确率并打印

    x_true = []
    x_false = []
    for i, label in enumerate(y_predict):
        if label == Y_train[i]:
            x_true.append(i)
        else:
            x_false.append(i)
    # 根据预测类别和真实类别标签的匹配情况，将每个样本索引进行区分，如果预测正确就加入正确样本索引，预测错误就加入到错误样本索引

    batch_size = 32
    nb_epoch = 25
    num_classes = 10
    #  设置训练批次大小、迭代轮数和类别数量

    for iter in range(4):
        # 循环生成4种变异情况
        save_dir = f'finetuned_models/{dataset}_{network}/iter_{iter}_models'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        # 设置保存路径，如果路径不存在则创建该目录
        y_predict[x_false] = np.random.randint(0, 10, size=len(x_false))
        #  将预测错误的索引内的标签进行随机的0-9的变化，得到变异后的预测标签
        y_predict_categorical = keras.utils.to_categorical(y_predict, num_classes=num_classes)
        #  将预测标签从类别标签转变为one-hot编码
        # checkpointer = keras.callbacks.ModelCheckpoint(os.path.join(save_dir, 'model_{epoch:03d}.h5'),
        # verbose=1, save_weights_only=False, period=1)
        checkpointer = keras.callbacks.ModelCheckpoint(os.path.join(save_dir, 'model_{epoch:03d}.h5'),
                                                       verbose=1, save_weights_only=False, save_freq=1)
        print(checkpointer)
        # 设置模型检查点回调，每一轮保存一次模型
        # 每训练一个epoch就根据所设定的保存路径和保存文件名称来保存完整的训练模型结构，输出保存信息
        model.fit(x_train, y_predict_categorical, verbose=1,
                  batch_size=batch_size, epochs=nb_epoch,
                  shuffle=True, callbacks=[checkpointer])
        # Epoch：整个训练数据集被完整地训练一次。Iteration：一个批次的数据被训练一次。
        # 例如，如果训练数据集有 1000 个样本，batch_size=100，那么：1 个 epoch = 10 个 iterations
        # 使用变异后的预测标签与训练集的像素数据进行重新训练，每批大小32，迭代25次，并在每次迭代前打乱训练数据的顺序
        # 训练完成后根据检查点回调保存变异模型文件
        # 每1种变异情况随机再生成25个变异模型
