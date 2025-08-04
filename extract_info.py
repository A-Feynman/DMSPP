import os
import argparse
import numpy as np
from tqdm import tqdm
import tools.data_utils as DataUtils
import tools.model_utils as ModelUtils
import time
if __name__ == "__main__":
    start_time = time.time()
    # os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="mnist")
    parser.add_argument("--network", "-n", help="Network", type=str, default="lenet5")
    args = parser.parse_args()
    dataset = args.dataset
    network = args.network

    for target in ["nature", "fgsm", "cw", "bim", "pgd"]:
        # 遍历不同的攻击类型(自然样本和对抗样本)
        x_test, y_test = DataUtils.get_candidate_general(target=target, name=dataset, network=network)
        # 根据不同的攻击类型获取相应数据集的数据部分的标签部分
        all_sample_size = x_test.shape[0]
        model = ModelUtils.load_model(network=network, dataset=dataset)
        y_predict = np.argmax(model.predict(x_test, verbose=0), axis=1)
        # 获取样本（测试集）的数量，并加载模型文件，利用模型对样本（测试集）进行预测
        # 得到样本（测试集）预测的one-hot编码标签，并转化为类别标签

        x_true = []
        x_false = []
        # 初始化列表，用于存储分类正确和错误的样本索引
        for i in range(all_sample_size):
            if y_test[i] == y_predict[i]:
                x_true.append(i)
            else:
                x_false.append(i)
        # 如果标签和预测结果一致，则将索引添加到正确的列表中，否则索引添加到错误的列表中

        trueOrFalse = []
        # 初始化列表，用于存储样本预测结果是否正确
        for i in range(all_sample_size):
            if y_test[i] == y_predict[i]:
                trueOrFalse.append(0)
            else:

                trueOrFalse.append(1)
        # 如果预测结果正确添加0到列表中，否则添加1到列表中

        res_dir = f"finetuned_prediction/{dataset}_{network}"
        # 定义结果保存路径
        for iteration in range(4):
            # 有40种变异情况，迭代4次
            print(iteration)
            combined_prediction = []
            # 初始化列表，用于将取出的预测结果进行堆叠
            # for iter in range(iteration):
            for iter in range(iteration + 1):
                # 每种变异情况迭代需要将前n种的变异情况的预测结果进行合并
                print(iter)
                if target == 'nature':
                    prediction = np.load(f"{res_dir}/iter_{iter}_models/prediction_target_{target}.npy")
                else:
                    prediction = np.load(f"{res_dir}/iter_{iter}_models/prediction_target_{target}.npy")
                # 如果是目标是nature则加载自然样本每种变异情况下的预测结果，否则加载对抗样本每种变异情况下的预测结果
                print(prediction.shape)
                if np.any(combined_prediction):
                    combined_prediction = np.vstack((combined_prediction, prediction))
                else:
                    combined_prediction = prediction
            print(combined_prediction.shape)
            # 如果当前的列表不为空，则将取出的预测结果垂直堆叠，如1x3列表与1X3列表能垂直堆叠成2X3列表，
            # 如果当前的列表为空，则将取出的预测结果直接存入

            mutate_matrix = []
            # 初始化变异矩阵，用于记录每次迭代中的预测结果的变化
            for i, item in tqdm(enumerate(combined_prediction)):
                # 每次读取1行堆叠的预测结果，每一行为一种变异情况的预测结果
                # row = np.zeros(all_sample_size, np.int)
                row = np.zeros(all_sample_size, int)
                # 初始化1行
                for j in range(all_sample_size):
                    if y_predict[j] != item[j]:
                        row[j] = 1
                mutate_matrix.append(row)
            # 如果该行中预测结果和（测试集使用原模型的预测结果）不同，找到该索引号，并将初始化行中对应索引号所指的值变为1
            # 并将该所改变的初始化行添加到变异矩阵中
            mutate_matrix = np.array(mutate_matrix)
            # 将突变矩阵转换为Numpy数组
            print(mutate_matrix.shape)

            save_dir = f"finetuned_prediction/{dataset}_{network}"
            # 定义保存路径
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            np.save(f"{save_dir}/prediction_{target}.npy", mutate_matrix)
            # 如果目录不存在则创建目录，保存变异矩阵到文件

            prediction_trans = []
            combined_prediction = np.array(combined_prediction)
            # 初始化概率分布矩阵，储存预测结果的概率分布，确保堆叠数据是Numpy数组
            for item in tqdm(combined_prediction.T):
                # 将堆叠数据进行转置，并取出一行
                # 这一行由测试集中的同一个图像数据经过不同的变异情况和变异模型得到的不同的预测结果
                label_count = np.zeros(10)
                # 初始化一个长度为 10 的数组，用于统计每个类别的出现次数
                for label in item:
                    label_count[label] += 1
                # 统计这一行的不同类别个数
                label_count /= np.sum(label_count)
                # 将计数结果归一化为概率分布
                prediction_trans.append(label_count)
                # 将当前这一行的概率分布添加到概率分布矩阵当中
            np.save(f'finetuned_prediction/{dataset}_{network}/prediction_trans_{target}.npy', prediction_trans)
            # 将概率分布矩阵保存到文件中
    end_time = time.time()
    print(f"代码运行时间: {end_time - start_time:.6f} 秒")