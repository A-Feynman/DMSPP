import os
import time
import numpy as np  # 导入NumPy库，用于数值计算
import argparse  # 导入argparse库，用于解析命令行参数

import pandas as pd
from matplotlib import pyplot as plt
from scipy.spatial.distance import pdist, squareform

import tools.data_utils as DataUtils  # 导入自定义的数据工具模块
import tools.model_utils as ModelUtils  # 导入自定义的模型工具模块

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# 创建命令行参数解析器
parser = argparse.ArgumentParser()
# 添加数据集参数，默认值为"mnist"
# parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="cifar10")
parser.add_argument("--dataset", "-d", help="Dataset", type=str, default="mnist")
# 添加网络模型参数，默认值为"lenet5"
# parser.add_argument("--network", "-n", help="Network", type=str, default="vgg16")
# parser.add_argument("--network", "-n", help="Network", type=str, default="resnet20")
parser.add_argument("--network", "-n", help="Network", type=str, default="lenet1")
# 解析命令行参数
args = parser.parse_args()
# 获取数据集名称
dataset = args.dataset
# 获取网络模型名称
network = args.network
# target = 'nature'
start_time = time.time()
for target in ['nature', 'fgsm', 'cw', 'bim', 'pgd']:
    print(target)
    # 获取测试数据和标签
    x_test, y_test = DataUtils.get_candidate_general(target=target, name=dataset, network=network)
    # 加载预训练模型
    model = ModelUtils.load_model(network=network, dataset=dataset)
    # 使用模型对测试数据进行预测，并获取预测结果的类别（最大概率对应的索引）
    y_predict = np.argmax(model.predict(x_test, verbose=0), axis=1)
    # 打印预测结果的形状
    print(y_predict.shape)
    # 加载经过微调的预测数据

    trans_matrix = np.load(f'finetuned_prediction/{dataset}_{network}/prediction_trans_nature.npy')
    # 加载概率分布矩阵
    substitute = np.load("substitute.npy")
    # 加载替代索引数组，用于对抗攻击类型

    if target in ['cw', 'bim', 'fgsm', 'pgd']:
        adv_trans_matrix = np.load(f'finetuned_prediction/{dataset}_{network}/prediction_trans_{target}.npy')
        # 加载对应对抗攻击目标的概率分布矩阵
        trans_matrix[substitute] = adv_trans_matrix[substitute]
    loaded_data = trans_matrix
    loaded_data = np.array(loaded_data)
    # 生成行索引
    row_indices = np.arange(loaded_data.shape[0])
    # 计算data2：1减去每行中对应y_predict索引的值
    data1 = loaded_data.sum(axis=1) - loaded_data[row_indices, y_predict]

    # 将data1和data2垂直堆叠，并转置为10000x2的矩阵
    t1 = np.load(f'cosine/{dataset}_{network}/cosine_{target}.npy').T
    data = np.vstack((data1, t1)).T  # 第一列是方差，第二列是概率
    data[:, 0] = (data[:, 0] - min(data[:, 0])) / (max(data[:, 0]) - min(data[:, 0]))
    data[:, 1] = (data[:, 1] - min(data[:, 1])) / (max(data[:, 1]) - min(data[:, 1]))


    def mean_distance(d1, d2):

        d = np.array([d1, d2]).T
        # 计算所有变量对的距离（返回压缩距离矩阵）
        v = np.var(d, axis=0, ddof=1) + 1e-10
        distances = pdist(d, metric='seuclidean', V=v) + 1e-10
        mean_distance_euclidean = np.mean(distances)
        return mean_distance_euclidean


    def fitness_function(individual, data_s):
        """适应度函数，计算f = v1 * x1 + v2 * x2，v2 = 1 - v1"""
        v1 = individual[0]
        v2 = individual[1]
        data_s = np.array(data_s)
        fx = v1 * data_s[:, 0] + v2 * data_s[:, 1]
        n = len(fx)
        f_index = np.lexsort((np.arange(n), -fx))
        f_index = f_index[:x_values]
        f1 = mean_distance(data_s[f_index, 0], data_s[f_index, 1])
        return f1


    def mutate(individual, mutation_rate=0.1):
        """变异操作：随机扰动并限制在 [0.01, 0.99] 范围内"""
        mutated = individual.copy()
        for i in range(len(mutated)):
            if np.random.rand() < mutation_rate:
                # 在 [0.01, 0.99] 范围内随机生成新值
                mutated[i] = np.random.uniform(0.01, 0.99)
        # 确保 v1 + v2 = 1
        mutated = [mutated[0], 1 - mutated[0]]  # 直接归一化
        return mutated


    def crossover(parent1, parent2):
        """交叉操作：加权平均并限制子代范围内"""
        alpha = np.random.uniform(0, 1)  # 交叉权重
        child1 = alpha * parent1[0] + (1 - alpha) * parent2[0]
        # 限制 child1 在 [0.01, 0.99]
        child1 = np.clip(child1, 0.01, 0.99)
        child2 = 1 - child1  # 重新计算 v2
        return [child1, child2], [child2, child1]  # 返回两个合法的子代


    def select(population, fitnesses):
        """轮盘赌选择父代个体"""
        fitnesses = np.array(fitnesses)
        normalized_fitness = np.max(fitnesses) - fitnesses + 1e-10
        prob = normalized_fitness / sum(normalized_fitness)
        idx = np.random.choice(len(population), p=prob)
        return population[idx]


    def initialize_population(pop_size):
        """初始化种群，确保 v1, v2 ∈ [0.01, 0.99] 且 v1 + v2 = 1"""
        population = []
        for _ in range(pop_size):
            v1 = np.random.uniform(0.01, 0.99)
            v2 = 1 - v1  # 确保 v1 + v2 = 1
            population.append([v1, v2])
        return population


    def genetic_algorithm(pop_size, generations, data_s):
        """遗传算法主流程"""
        # 初始化种群
        population = initialize_population(pop_size)
        population_min = []
        population_best_values = []
        elite_size = 2  # 保留的精英数量
        for generation in range(generations):
            # 计算适应度
            fitnesses = [fitness_function(ind, data_s) for ind in population]
            best_fitness = min(fitnesses)
            best_index = fitnesses.index(best_fitness)
            print(f"Generation {generation}: Best Fitness = {best_fitness}")
            population_min.append(population[best_index])
            population_best_values.append(best_fitness)
            elite_indices = np.argsort(fitnesses)[:elite_size]
            elites = [population[i].copy() for i in elite_indices]
            new_population = elites.copy()
            for _ in range((pop_size - elite_size) // 2):
                parent1 = select(population, fitnesses)
                parent2 = select(population, fitnesses)
                child1, child2 = crossover(parent1, parent2)
                new_population.extend([mutate(child1), mutate(child2)])

            population = new_population

        # 返回最佳个体
        best_index_min = population_best_values.index(min(population_best_values))
        plt.clf()
        plt.plot(
            range(generations),
            np.array(population_best_values),
            marker='.',  # 使用小点 '.' 而不是圆圈 'o'
            label='迭代过程',
            color='red',
            linestyle='-',
            linewidth=1,  # 使用更细的线
            markersize=4  # 更小的点
        )
        plt.title(f"{dataset}_{network}_{target}选择{x_values}个测试用例迭代过程")
        plt.xlabel("迭代次数")
        plt.ylabel("适应度")
        plt.autoscale(enable=True, axis='y', tight=True)  # 自动调整y轴范围
        plt.savefig(f"{dataset}_{network}_{target}_{x_values}.png", dpi=300, bbox_inches='tight')
        best_individual = population_min[best_index_min]
        return np.round(best_individual / np.sum(best_individual), 6)


    if __name__ == "__main__":
        save_path = f"GA-results/{dataset}_{network}"
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        save_path_0 = f"GA-parameters/{dataset}_{network}"
        if not os.path.exists(save_path_0):
            os.makedirs(save_path_0)
        V = []
        for x_values in [500, 1000]:
            best_solution = genetic_algorithm(20, 200, data)
            best_solution = np.array(best_solution)
            print(best_solution.shape)
            print("Best solution found:", best_solution)
            print("Fitness of best solution:", fitness_function(best_solution, data))
            print(sum(best_solution))
            v1 = np.round(best_solution[0], 6)
            v2 = np.round(best_solution[1], 6)
            print('参数')
            print(v1, v2)
            V.append([v1, v2])
            fx = v1 * data[:, 0] + v2 * data[:, 1]
            n = len(fx)
            f_index = np.lexsort((np.arange(n), -fx))
            f_index = f_index[:x_values]
            mixs = np.array(f_index, dtype=object)
            save_file = os.path.join(save_path, f'{target}_{x_values}_results.npy')
            np.save(save_file, mixs)
        df = pd.DataFrame(np.array(V), columns=['v1', 'v2'], index=[500, 1000])
        df.to_csv(os.path.join(save_path_0, f'{dataset}_{network}_{target}_parameters.csv'))
end_time = time.time()
print(f"代码运行时间: {end_time - start_time:.6f} 秒")
