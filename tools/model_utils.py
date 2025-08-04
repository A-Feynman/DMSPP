import os
import keras
from keras.optimizers import SGD, Adadelta


def load_model(dataset, network):
    model_name = f"{dataset}_{network}.h5"
    if os.path.exists(os.path.join("data/models", model_name)):
        print(os.path.join("data/models", model_name))
        model = keras.models.load_model(os.path.join("data/models", model_name))
    else:
        raise NotImplementedError(f"No such model for {model_name}")
    # 根据数据集名称和网络模型名称构建文件名并根据系统路径查找模型文件，如果存在就加载模型文件，否则提示不存在文件。

    if network == 'vgg16':
        model.compile(loss='categorical_crossentropy', optimizer=SGD(lr=1e-3, momentum=0.9), metrics=['accuracy'])
    else:
        model.compile(loss='categorical_crossentropy',
                      optimizer='Adadelta', metrics=['accuracy'])
    #  如果文件网络模型为vgg16使用SGD优化器编译，否则使用Adadelta优化器编译
    return model


def recompile(network, model):
    if network == 'vgg16':
        model.compile(loss='categorical_crossentropy', optimizer=SGD(lr=1e-3, momentum=0.9), metrics=['accuracy'])
    else:
        model.compile(loss='categorical_crossentropy',
                      optimizer='adadelta', metrics=['accuracy'])
    #  如果文件网络模型为vgg16使用SGD优化器编译，否则使用Adadelta优化器编译
