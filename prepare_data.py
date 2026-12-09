# prepare_data.py
import os
import pickle
import numpy as np
import torch
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision import transforms


def prepare_cifar10(data_dir):
    """准备 CIFAR-10 数据集"""
    os.makedirs(data_dir, exist_ok=True)

    # 下载并保存训练集
    train_dataset = CIFAR10(root=data_dir, train=True, download=True)
    train_data = {
        b'data': train_dataset.data.transpose(0, 3, 1, 2).reshape(50000, -1),
        b'labels': train_dataset.targets
    }

    with open(os.path.join(data_dir, 'train'), 'wb') as f:
        pickle.dump(train_data, f)


    # 下载并保存测试集
    test_dataset = CIFAR10(root=data_dir, train=False, download=True)
    test_data = {
        b'data': test_dataset.data.transpose(0, 3, 1, 2).reshape(10000, -1),
        b'labels': test_dataset.targets
    }

    with open(os.path.join(data_dir, 'test'), 'wb') as f:
        pickle.dump(test_data, f)

    # 保存元数据
    meta = {
        'label_names': ['airplane', 'automobile', 'bird', 'cat', 'deer',
                        'dog', 'frog', 'horse', 'ship', 'truck']
    }

    with open(os.path.join(data_dir, 'batches.meta'), 'wb') as f:
        pickle.dump(meta, f)

    print(f"CIFAR-10 数据集已准备在 {data_dir}")


def prepare_cifar100(data_dir):
    """准备 CIFAR-100 数据集"""
    os.makedirs(data_dir, exist_ok=True)

    # 下载并保存训练集
    train_dataset = CIFAR100(root=data_dir, train=True, download=True)
    train_data = {
        b'data': train_dataset.data.transpose(0, 3, 1, 2).reshape(50000, -1),
        b'fine_labels': train_dataset.targets,
        b'coarse_labels': [train_dataset.targets[i] for i in range(len(train_dataset.targets))]  # 简化处理
    }

    with open(os.path.join(data_dir, 'train'), 'wb') as f:
        pickle.dump(train_data, f)

    # 下载并保存测试集
    test_dataset = CIFAR100(root=data_dir, train=False, download=True)
    test_data = {
        b'data': test_dataset.data.transpose(0, 3, 1, 2).reshape(10000, -1),
        b'fine_labels': test_dataset.targets,
        b'coarse_labels': [test_dataset.targets[i] for i in range(len(test_dataset.targets))]  # 简化处理
    }

    with open(os.path.join(data_dir, 'test'), 'wb') as f:
        pickle.dump(test_data, f)

    # 保存元数据
    meta = {
        'fine_label_names': [f'fine_label_{i}' for i in range(100)],  # 简化处理
        'coarse_label_names': [f'coarse_label_{i}' for i in range(20)]  # 简化处理
    }

    with open(os.path.join(data_dir, 'meta'), 'wb') as f:
        pickle.dump(meta, f)

    print(f"CIFAR-100 数据集已准备在 {data_dir}")


if __name__ == '__main__':
    # 准备 CIFAR-10 数据集
    prepare_cifar10('data/cifar10/data/cifar10')

    # 准备 CIFAR-100 数据集
    prepare_cifar100('data/cifar100')