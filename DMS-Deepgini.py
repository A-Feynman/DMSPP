import os
import argparse
import time

import keras
import numpy as np
import pandas as pd
from tools.data_utils import get_candidate_general, get_train_general
from tools.data_utils import get_finetune_info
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
    # 计算预测错误个数：真实标签预测标签不一致的样本数量
    diverse_fault_num = diverse_errors_num(y, y_psedu)
    print("diverse_fault_num  : {}/{}".format(diverse_fault_num, 90))
    # 计算多样性错误数：调用diverse_errors_num函数返回错误多样性的个数，因为错误多样性（真实值，预测值）共有90种
    # 真实值0-9有10种，而预测值有0-9有10种排除一种与真实值一样的值还剩下9种，故共有9x10=90种
    return fault_num, diverse_fault_num


def exp_gini():
    pred_test_prob = model.predict(x_test)
    # 获取测试集的预测概率
    metrics = np.sum(pred_test_prob ** 2, axis=1)
    # 通过对预测概率的平方求和来计算一个“度量”，按样本计算
    rank_lst = np.argsort(metrics)
    # 对度量进行升序排序并返回排序后的索引
    return rank_lst


def exp_dms(target, class_Dic, selectedSize):
    killNum, finetune_predict_all = get_finetune_info(target, dataset, network)
    # 获取通过变异后的信息，包括每个样本的“杀伤力”分数（killNum）和微调概率预测结果（finetune_predict_all）
    selectedIdx = []
    spare = []
    # 初始化两个列表，selectedIdx 存储最终选择的索引，spare 存储那些可能被留下来作为备用的索引
    for label in class_Dic:
        # 遍历类别字典中的每个标签（class_Dic 是一个字典，键为标签，值为该标签的样本索引列表）
        candidates = np.array(class_Dic[label])
        # 从 class_Dic 中获取该标签下的候选样本（即该类别的所有样本索引）
        selectedSizeFromClass = int(np.around(len(candidates) / all_sample_size * selectedSize))
        # 计算该类别中选择的样本数量，selectedSize 从全样本数按比例分配到每个类别
        subclass_Dic = {}
        # 用来存储每个子类（预测标签）的样本，格式为子类标签 -> 该标签下的样本列表
        for outer in candidates:
            # 遍历该类别下的所有候选样本
            majorLabel1 = finetune_predict_all[outer]
            # 获取该样本对应的预测概率最大值对应的类别（索引）
            if majorLabel1 == label:
                spare.append(outer)  # 将其作为备用样本（符合该类别的正确预测）
            # 如果该样本的预测概率最大的标签与当前类别标签一致，说明该样本是目标类别的正确预测
            else:
                # 否则根据预测标签将其分类到不同的子类中
                if majorLabel1 not in subclass_Dic:
                    subclass_Dic[majorLabel1] = []
                subclass_Dic[majorLabel1].append(outer)

        for label2 in subclass_Dic:
            # 对每个子类（预测标签）进行处理
            subclass_Dic[label2] = np.array(subclass_Dic[label2])
            subclass_Dic[label2] = subclass_Dic[label2][np.argsort(-killNum[subclass_Dic[label2]])]
            # 获取该子类下所有的候选样本，并按 killNum 降序排序，killNum 表示每个样本在不同变异模型中预测错误个数的总和
            subSelectedSize = max(
                int(np.around(len(subclass_Dic[label2]) / len(candidates) * selectedSizeFromClass)), 1)
            # 根据子类的比例计算需要从该子类中选择的样本数量
            # subSelectedSize = int(np.around(len(subclass_Dic[label2]) / len(candidates) * selectedSizeFromClass))
            selectedIdx.extend(subclass_Dic[label2][:subSelectedSize])
            # 将选择的样本加入最终的选中样本索引列表 selectedIdx 中
            if subSelectedSize < len(subclass_Dic[label2]):
                spare.extend(subclass_Dic[label2][subSelectedSize:])
            # 如果该子类的样本数大于选择数，则剩余的样本加入备用列表 spare 中
    spare = np.array(spare)
    # 将 spare 列表转换为 NumPy 数组，便于后续处理
    spare = spare[np.argsort(-killNum[spare])]
    # 根据 killNum 对 spare 中的样本按降序进行排序
    if len(selectedIdx) < selectedSize:
        # 如果已选择的样本数小于目标选择数量，则从 spare 中补充更多样本
        extraSize = selectedSize - len(selectedIdx)
        selectedIdx.extend(spare[:extraSize])
    elif len(selectedIdx) > selectedSize:
        # 如果已选择的样本数超过目标选择数量，则删除多余的样本
        print(len(selectedIdx), selectedSize)
        extraSize = len(selectedIdx) - selectedSize
        remove_lst = np.array(selectedIdx)[np.argsort(killNum[selectedIdx])[:extraSize]]
        # 根据killNum按升序排序，从中去除一些killnum分数较低的样本
        # np.argsort函数返回的是排序后的索引值而不是内容值
        # remove_lst为killnum排序最小的一些数对应的索引值
        for idx in remove_lst:
            selectedIdx.remove(idx)
        # 移除selectedIdx中值等于idx的元素
    return selectedIdx


def exp_simple_dms(target):
    killNum, _ = get_finetune_info(target, dataset, network)
    # 调用 get_finetune_info 函数，获取 'killNum' 和 'finetune_predict_all'（第二个返回值未使用）
    rank_lst = np.argsort(-killNum)
    # 使用 np.argsort 对 killNum 数组中的元素进行排序
    # np.argsort(-killNum) 表示按降序排列 killNum 数组的索引
    # 因为 np.argsort 默认按升序排序，因此通过对 killNum 取负号来实现降序排序
    return rank_lst


if __name__ == '__main__':

    # os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="cifar10")
    # parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="mnist")
    # parser.add_argument("--network", "-n", help="Network", type=str, default="lenet1")
    # parser.add_argument("--network", "-n", help="Network", type=str, default="vgg16")
    parser.add_argument("--network", "-n", help="Network", type=str, default="resnet20")
    args = parser.parse_args()
    dataset = args.dataset
    network = args.network

    global model, x_test, y_test, y_test_psedu
    save_path_1 = f"results_2/fault/{dataset}_{network}"
    if not os.path.exists(save_path_1):
        os.makedirs(save_path_1)
    save_path_2 = f"results_2/diversity/{dataset}_{network}"
    if not os.path.exists(save_path_2):
        os.makedirs(save_path_2)
    # 声明全局变量，设置保存路径，如果路径不存在，则创建该路径
    data1, data2, index = [], [], []
    last_column_fault, last_column_diversity = [], []
    columns = [500, 1000]
    # 初始化数据存储列表，如果研究问题类型为fault则列数为100到1000，步长为100
    # 否则如果是diversity，列数为50到500，步长为50
    start_time = time.time()
    baselines = ['Deepgini', 'simple_DMS', 'DMS']
    # 定义基线方法列表
    for target in ['nature', 'cw', 'bim', 'fgsm', 'pgd']:
        print('....................................')
        print(target)
        print('....................................')
        # 遍历不同的目标攻击类型
        index.extend([target + '_' + m for m in baselines])
        # 扩展索引列表，格式为 "target_baselines"
        model = load_model(dataset, network)
        # 加载基础模型
        x_test, y_test = get_candidate_general(target, dataset, network)
        # 获取对应目标攻击类型测试集的数据部分和标签部分
        all_sample_size = x_test.shape[0]
        # 获取测试的总数量
        y_test_psedu = get_psedu_label(model, x_test)
        # 调用函数并利用基础模型对测试集的数据部分进行预测
        fault_num_all, diverse_num_all = fault_detection(y_test, y_test_psedu)
        # 计算预测错误的个数，以及预测错误多样性的个数
        last_column_fault.extend(np.tile(fault_num_all, len(baselines)))
        last_column_diversity.extend(np.tile(diverse_num_all, len(baselines)))
        #  将预测错误个数和错误多样性个数根据基线方法个数进行生成，即fault_num_all=3,len(baselines)=5,生成[3,3,3,3,3]
        #  拓展结果存储在last_column_fault, last_column_diversity中

        rank_simple_dms = exp_simple_dms(target)
        rank_gini = exp_gini()

        # 计算不同基线方法的排名

        bug_detection_gini, bug_diversity_gini = [], []
        bug_detection_my2, bug_diversity_my2 = [], []
        bug_detection_my, bug_diversity_my = [], []
        # 初始化存储不同基线方法的预测错误和错误多样性结果的列表

        all_sample_size = x_test.shape[0]
        # 获取测试集的总数
        class_Dic = {}
        # 初始化一个空字典，用于存储类别标签和对应的样本索引
        for i, label in enumerate(y_test_psedu):
            # 遍历 `y_test_psedu` 中的标签，并获取索引 `i` 和标签 `label`
            if label not in class_Dic:
                # 如果当前标签 `label` 不在字典中
                class_Dic[label] = []
                # 创建一个新的空列表，用于存储当前标签的样本索引
            class_Dic[label].append(i)
            # 将当前样本的索引 `i` 添加到对应标签 `label` 的列表中

        for num in columns:
            # 计算不同基线方法的预测错误百分数和错误多样性数，并保存选择100，200，...，1000个数据的计算结果
            # 预测错误百分数为通过利用基线方法排序计算得到的预测错误数与原本计算的预测错误数的比值
            fault_num_gini, diverse_num_gini = fault_detection(y_test[rank_gini][:num], y_test_psedu[rank_gini][:num])
            bug_detection_gini.append(np.around(fault_num_gini / fault_num_all * 100, 2))
            bug_diversity_gini.append(diverse_num_gini)

            fault_num_my2, diverse_num_my2 = fault_detection(y_test[rank_simple_dms][:num],
                                                             y_test_psedu[rank_simple_dms][:num])
            bug_detection_my2.append(np.around(fault_num_my2 / fault_num_all * 100, 2))
            bug_diversity_my2.append(diverse_num_my2)

            selectedIdx_dms = exp_dms(target, class_Dic, num)
            # 调用exp_my函数计算基线方法，得到相应数量的索引值
            fault_num_my, diverse_num_my = fault_detection(y_test[selectedIdx_dms], y_test_psedu[selectedIdx_dms])
            bug_detection_my.append(np.around(fault_num_my / fault_num_all * 100, 2))
            bug_diversity_my.append(diverse_num_my)

        data1.append(bug_detection_gini)
        data1.append(bug_detection_my2)
        data1.append(bug_detection_my)
        data2.append(bug_diversity_gini)
        data2.append(bug_diversity_my2)
        data2.append(bug_diversity_my)

        # 打印数据形状
        data1 = np.hstack((np.array(data1), np.expand_dims(last_column_fault, axis=1)))
        data2 = np.hstack((np.array(data2), np.expand_dims(last_column_diversity, axis=1)))
        # 根据研究问题类型将最后一列数据添加到结果数据中，进行横向堆叠
        columns.append('all')
        print(columns)
        print(index)
        df1 = pd.DataFrame(np.array(data1), columns=columns, index=index)
        df2 = pd.DataFrame(np.array(data2), columns=columns, index=index)
        df1.to_csv(os.path.join(save_path_1, f"{dataset}_{network}_{target}_fault.csv"))
        df2.to_csv(os.path.join(save_path_2, f"{dataset}_{network}_{target}_diversity.csv"))
        columns.pop()
        data1 = []
        data2 = []
        last_column_fault = []
        last_column_diversity = []
        index = []
    end_time = time.time()
    print(f"代码运行时间: {end_time - start_time:.6f} 秒")
