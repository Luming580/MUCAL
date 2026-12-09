import argparse
import os
import torch


def parse_args():
    print(os.getcwd())
    parser = argparse.ArgumentParser()
    basic = parser.add_argument_group('basic', 'basic settings')
    basic.add_argument('--log-level', type=str, choices=['info', 'debug'], default='info')
    basic.add_argument('--random-seed', type=int, default=44)
    basic.add_argument('--np-random-seed', type=int, default=44)
    basic.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    basic.add_argument('--model-dir', type=str, required=False, default=r"./my_models")
    basic.add_argument('--optimizer', type=str, default='sgd')
    basic.add_argument('--learning-rate', type=float, default=0.1)
    basic.add_argument('--momentum', type=float, default=0.9)
    basic.add_argument('--beta1', type=float, default=0.9)
    basic.add_argument('--beta2', type=float, default=0.999)
    basic.add_argument('--weight-decay', type=float, default=0.0005)

    network = parser.add_argument_group('network', 'network parameters')
    network.add_argument('--architecture', type=str, default='resnet18_v2')
    network.add_argument('--pretrained', action='store_true', default=False)
    network.add_argument('--thumbnail', action='store_true', default=False)

    initialization = parser.add_argument_group('initialization', 'initialization params')
    initialization.add_argument('--initializer', type=str, default='xavier')
    initialization.add_argument('--init-type', type=str, default='normal')
    initialization.add_argument('--factor-type', type=str, default='avg')
    initialization.add_argument('--magnitude', type=float, default=1.0)
    initialization.add_argument('--slope', type=float, default=0.25)
    initialization.add_argument('--sigma', type=float, default=0.01)

    dataset = parser.add_argument_group('dataset', 'dataset parameters')
    dataset.add_argument('--name', type=str, default='cifar100', required=False)
    dataset.add_argument('--data-dir', type=str, default=r'script/data/cifar100', required=False)
    dataset.add_argument('--data-shape', type=int, nargs='+', default=[3,32,32], required=False)
    dataset.add_argument('--batch-size', type=int, default=200)
    dataset.add_argument('--shuffle', action='store_true', default=True)
    dataset.add_argument('--num-workers', type=int, default=1)

    augmentation = parser.add_argument_group('augmentation', 'augmentation parameters')
    augmentation.add_argument('--rand-crop', action='store_true', default=True)
    augmentation.add_argument('--rand-resize', action='store_true', default=False)
    augmentation.add_argument('--rand-gray', action='store_true', default=False)
    augmentation.add_argument('--rand-mirror', action='store_true', default=True)
    augmentation.add_argument('--color-jittering', action='store_true', default=False)
    augmentation.add_argument('--pca-noise', action='store_true', default=False)

    query = parser.add_argument_group('query', 'query parameters')
    query.add_argument('--feedback-type', type=str, default='full')#
    query.add_argument('--active-instance', action='store_true', default=True)
    query.add_argument('--active-question', action='store_true', default=False)
    query.add_argument('--least-confident', action='store_true', default=True)
    query.add_argument('--entropy', action='store_true', default=False)#
    query.add_argument('--MS', action='store_true', default=False)#
    query.add_argument('--ent-gradnorm', action='store_true', default=False)  #
    query.add_argument('--gpal', action='store_true', default=False)  #
    query.add_argument('--joda', action='store_true', default=False)  #
    query.add_argument('--vagery', action='store_true', default=False)  #
    query.add_argument('--REFINE', action='store_true', default=False)  #
    query.add_argument('--question-set', type=str, default='wordnet')#
    query.add_argument('--total-money', type=int, default=500000)#总成本,一共10轮!!!
    query.add_argument('--score-rule', type=str, default='EIG-COST')#
    query.add_argument('--round-budget-cost', type=int, default=50000)#每轮成本!!!cifar10是25000!!! cifar100是50000!!! imagenet200是300000!!!
    query.add_argument('--ifdiscount', action='store_true', default=False)#采集函数是否使用折扣成本,true是使用折扣成本,false是使用普通成本!!!
    query.add_argument('--ifcost', action='store_true', default=False)#采集函数是否使用成本,true是使用成本,false是不使用成本!!!
    query.add_argument('--uncertainty', action='store_true', default=False)  # 采集函数中是否使用不确定性!!!
    query.add_argument('--hybrid_mode', action='store_true', default=False)  # 是否使用边际效益!!!
    query.add_argument('--decay_alpha', type=float, default=0.2)  # 采集函数中是否使用不确定性

    query.add_argument('--halc-candidate-cap', type=int, default=20000)#HALC候选对数量上限
    query.add_argument('--halc-poss-iter', type=int, default=2000000)#HALC POSS随机游走迭代次数

    parser.add_argument('--use_clip_entropy', action='store_true', default=False)#!!!!!!是否增加样本复杂ranhou
    parser.add_argument('--clip_entropy_path', type=str, default='script/data/cifar100/cifar100_clip_entropy_train.npz')


    # prelabeled
    label = parser.add_argument_group('label', 'labeling parameters')
    label.add_argument('--prelabel-ratio', type=float, default=0)

    loss = parser.add_argument_group('loss', 'loss related')
    loss.add_argument('--normalize-loss', action='store_true', default=True)

    optimization = parser.add_argument_group('optimization', 'optimization parameters')
    optimization.add_argument('--optimize-from-scratch', action='store_true', default=True)#
    optimization.add_argument('--max-optimize-epoch', type=int, default=75)
    optimization.add_argument('--min-optimize-epoch', type=int, default=1)
    optimization.add_argument('--reinit-round', type=int, default=1)#

    args = parser.parse_args()
    return args