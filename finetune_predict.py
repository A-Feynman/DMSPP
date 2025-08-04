import keras
import argparse
import os
import numpy as np
from tqdm import tqdm
from keras import backend as K

import tools.data_utils as DataUtils
import tools.model_utils as ModelUtils

if __name__ == "__main__":

    # os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", help="Dataset",
                        type=str, default="cifar10")
    parser.add_argument("--network", "-n", help="Network",
                        type=str, default="resnet20")
    args = parser.parse_args()
    dataset = args.dataset
    network = args.network

    targets = ["nature", "fgsm", "cw", "bim", "pgd"]
    # 定义对抗性攻击的类型
    for target in targets:
        # 遍历各种攻击类型
        if target == 'nature':
            shape = DataUtils.dataset_shape(name=dataset)
            inputs, labels = DataUtils.get_clean_general(dataset, network, shape)
        # 如果是nature（自然数据集），获取数据集对应的形状，获取测试集的数据部分和标签部分
        else:
            inputs, labels = DataUtils.get_adv_general(target, dataset, network)
        print(inputs.shape)
        # 否则，获取其他对应对抗样本数据部分和标签部分
        # all_sample_size = inputs.shape[0]
        # model = ModelUtils.load_model(network=network, dataset=dataset)
        # y_predict = np.argmax(model.predict(inputs, verbose=0), axis=1)
        # 获取样本（测试集）的数量，并加载模型文件，利用模型对样本（测试集）进行预测
        # 得到样本（测试集）预测的one-hot编码标签，并转化为类别标签

        for iter in range(4):
            # 遍历4个变异情况
            model_dir = f'finetuned_models/{dataset}_{network}/iter_{iter}_models'
            save_dir = f'finetuned_prediction/{dataset}_{network}/iter_{iter}_models'
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            # 给出每种变异情况的保存目录
            # 新预测结果的保存目录，如果保存目录不存在，就新建一个保存目录
            prediction = []
            # 用于存放所有变异模型预测结果的列表
            finetuned_models = [f'model_{str(num).zfill(3)}.h5' for num in range(1, 26)]
            # 每1种变异情况具有25个变异模型，得到每1种变异情况所有的25个变异模型文件名
            for model_name in tqdm(finetuned_models):
                K.clear_session()
                # 清理keras后端会话，防止内存泄露
                # tf.reset_default_graph()
                model = keras.models.load_model(f"{model_dir}/{model_name}")
                # 加载变异后的模型
                single_mutate_prediction = np.argmax(model.predict(inputs, verbose=0), axis=1)
                print(model_name)
                print(single_mutate_prediction.shape)
                # 利用变异模型对样本（测试集）进行预测，得到样本（测试集）预测的one-hot编码标签，并转变为预测的类别标签
                prediction.append(single_mutate_prediction)
                # 将所有25个变异模型的预测结果都保存到同一列表里,变为25X10000的列表
            print(iter)
            print(np.array(prediction).shape)
            # 打印所有25个变异模型集合的预测结果的形状
            np.save(f"{save_dir}/prediction_target_{target}.npy", np.array(prediction))
            # 将每1种变异情况的所有变异模型的预测结果进行保存到一个文件夹里
