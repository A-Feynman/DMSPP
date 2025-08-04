import time

import numpy as np
import os
import argparse
import pandas as pd
from tools.data_utils import get_candidate_general
from tools.model_utils import load_model


def get_psedu_label(m, x):
    pred_test_prob = m.predict(x)
    y_test_psedu = np.argmax(pred_test_prob, axis=1)
    # 利用模型对样本（测试集）进行预测，得到样本（测试集）预测的one-hot编码标签，并转变为预测的类别标签
    return y_test_psedu


def diverse_errors_num(y_s, y_psedu):
    fault_pair_arr = []
    # 用于存储唯一的错误对 (y_s_temp, y_psedu_temp)
    fault_idx_arr = []
    # 用于存储这些错误对的索引位置
    for ix, (y_s_temp, y_psedu_temp) in enumerate(zip(y_s, y_psedu)):
        # 使用zip将y_s 和 y_psedu的单个元素合并为一个元组，并使用 enumerate 遍历 y_s 和 y_psedu 的元素及其索引
        if y_s_temp == -1:
            continue
        # 如果 y_s_temp 为 -1，跳过此元素
        elif y_s_temp == y_psedu_temp:
            continue
        # 如果 y_s_temp 和 y_psedu_temp 相同，说明没有错误，继续检查下一个元素
        else:
            # 如果 y_s_temp 和 y_psedu_temp 不同
            key = (y_s_temp, y_psedu_temp)
            # 创建一个由 y_s_temp 和 y_psedu_temp 组成的元组作为错误对的键
            if key not in fault_pair_arr:
                # 检查该错误对是否已经出现过，如果没有出现过，就添加到 fault_pair_arr 中
                fault_pair_arr.append(key)
                # 存储唯一的错误对
                fault_idx_arr.append(ix)
                # 存储该错误对的索引
    return len(fault_idx_arr)


def fault_detection(y, y_psedu):
    fault_num = np.sum(y != y_psedu)
    print("fault num : {}".format(fault_num))
    x = []
    for i, j in enumerate(y_psedu):
        if y[i] != j:
            x.append(i)

    # 计算预测错误个数：真实标签预测标签不一致的样本数量
    diverse_fault_num = diverse_errors_num(y, y_psedu)
    print("diverse_fault_num  : {}/{}".format(diverse_fault_num, 90))
    # 计算多样性错误数：调用diverse_errors_num函数返回错误多样性的个数，因为错误多样性（真实值，预测值）共有90种
    # 真实值0-9有10种，而预测值有0-9有10种排除一种与真实值一样的值还剩下9种，故共有9x10=90种
    return fault_num, diverse_fault_num, x


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="cifar10")
    # parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="mnist")
    # parser.add_argument("--network", "-n", help="Network", type=str, default="vgg16")
    parser.add_argument("--network", "-n", help="Network", type=str, default="resnet20")
    # parser.add_argument("--network", "-n", help="Network", type=str, default="lenet5")
    args = parser.parse_args()
    dataset = args.dataset
    network = args.network
    fault = []
    diverse = []
    start_time = time.time()
    for target in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
        fault_1 = []
        diverse_1 = []
        for x_values in [500, 1000]:
            rank_GA = np.load(f'GA-results/{dataset}_{network}/{target}_{x_values}_results.npy', allow_pickle=True)
            rank_GA = rank_GA.astype(int)
            global model, x_test, y_test, y_test_psedu
            last_column_fault, last_column_diversity = [], []
            model = load_model(dataset, network)
            x_test, y_test = get_candidate_general(target, dataset, network)
            y_test_psedu = get_psedu_label(model, x_test)
            fault_num_all, diverse_num_all, index_x = fault_detection(y_test, y_test_psedu)
            last_column_fault.extend(np.tile(fault_num_all, 1))
            last_column_diversity.extend(np.tile(diverse_num_all, 1))
            print('............................................................')
            print('............................................................')
            print(f'{dataset}_{network}_{target}_{x_values}')
            print('............................................................')
            print('............................................................')
            fault_num_MOGA, diverse_num_MOGA, index_x = fault_detection(y_test[rank_GA[0:x_values]],
                                                                        y_test_psedu[rank_GA[0:x_values]])
            print("fault rate : {}".format(np.around(fault_num_MOGA / fault_num_all * 100, 2)))
            fault_1.append(np.around(fault_num_MOGA / fault_num_all * 100, 2))
            # fault_1.append(fault_num_MOGA)
            diverse_1.append(diverse_num_MOGA)
        fault_1.append(fault_num_all)
        diverse_1.append(diverse_num_all)
        fault.append(fault_1)
        diverse.append(diverse_1)
    save_path_1 = f"results_1/fault/{dataset}_{network}"
    if not os.path.exists(save_path_1):
        os.makedirs(save_path_1)
    df = pd.DataFrame(np.array(fault), columns=['500', '1000', 'all'], index=['nature', 'fgsm', 'cw', 'bim', 'pgd'])
    df.to_csv(os.path.join(save_path_1, f'{dataset}_{network}_fault.csv'))

    save_path_2 = f"results_1/diversity/{dataset}_{network}"
    if not os.path.exists(save_path_2):
        os.makedirs(save_path_2)
    df = pd.DataFrame(np.array(diverse), columns=['500', '1000', 'all'], index=['nature', 'fgsm', 'cw', 'bim', 'pgd'])
    df.to_csv(os.path.join(save_path_2, f'{dataset}_{network}_diversity.csv'))
    end_time = time.time()
    print(f"代码运行时间: {end_time - start_time:.6f} 秒")