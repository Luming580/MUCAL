import logging
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.resnet import Bottleneck


def get_initializer(args):
    """返回对应的权重初始化函数"""
    def init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if args.initializer == 'xavier':
                if args.init_type == 'normal':
                    nn.init.xavier_normal_(m.weight, gain=args.magnitude)
                else:  # uniform
                    nn.init.xavier_uniform_(m.weight, gain=args.magnitude)
            elif args.initializer == 'kaiming':
                if args.init_type == 'normal':
                    nn.init.kaiming_normal_(m.weight, a=args.slope, mode='fan_in', nonlinearity='leaky_relu')
                else:  # uniform
                    nn.init.kaiming_uniform_(m.weight, a=args.slope, mode='fan_in', nonlinearity='leaky_relu')
            elif args.initializer == 'normal':
                nn.init.normal_(m.weight, mean=0, std=args.sigma)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    return init_weights


def reinit_network(net, args):
    """重新初始化网络权重"""
    net.apply(get_initializer(args))


def make_small_resnet(block, layers, num_classes):
    """
    构建适合小尺寸图像 (CIFAR: 32x32, TinyImageNet: 64x64) 的 ResNet。

    与标准 torchvision ResNet 的两个关键区别：
    1. conv1: 7x7/stride=2 → 3x3/stride=1 —— 保留更多空间信息
    2. 去掉紧接 conv1 的 maxpool —— 避免对小特征图过早下采样

    特征图尺寸变化 (输入 32x32):
      conv1 → 32x32 → layer1 → 32x32 → layer2 → 16x16
      → layer3 → 8x8 → layer4 → 4x4 → avgpool → 1x1

    特征图尺寸变化 (输入 64x64):
      conv1 → 64x64 → layer1 → 64x64 → layer2 → 32x32
      → layer3 → 16x16 → layer4 → 8x8 → avgpool → 1x1
    """
    class SmallResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            # 注意：此处没有 maxpool

            self.layer1 = self._make_layer(block, 64, layers[0])
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

            # 权重初始化
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
            nn.init.normal_(self.fc.weight, 0, 0.01)
            nn.init.constant_(self.fc.bias, 0)

        def _make_layer(self, block, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * block.expansion,
                             kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes * block.expansion),
                )
            layers_list = []
            layers_list.append(block(self.inplanes, planes, stride, downsample))
            self.inplanes = planes * block.expansion
            for _ in range(1, blocks):
                layers_list.append(block(self.inplanes, planes))
            return nn.Sequential(*layers_list)

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
            return x

    return SmallResNet()


def init_network(classes, device, args):
    """
    初始化网络模型。
    - resnet18_v2: 使用标准 torchvision ResNet18
    - resnet50_v2: 默认使用适合小图的 Custom ResNet50（3x3 stem, 无 maxpool）；
                   仅当 --pretrained 时使用标准 ResNet50
    """
    if args.architecture == 'resnet18_v2':
        if args.pretrained:
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            net = models.resnet18(weights=None)
        num_ftrs = net.fc.in_features
        net.fc = nn.Linear(num_ftrs, classes)
        if not args.pretrained:
            for m in net.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
            nn.init.normal_(net.fc.weight, 0, 0.01)
            nn.init.constant_(net.fc.bias, 0)

    elif args.architecture == 'resnet50_v2':
        if args.pretrained:
            # 预训练模式：使用标准 ResNet50（ImageNet 224x224 输入）
            net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            num_ftrs = net.fc.in_features
            net.fc = nn.Linear(num_ftrs, classes)
        else:
            # 默认模式：使用适合小图的 Custom ResNet50
            # Bottleneck * [3, 4, 6, 3] = ResNet50
            net = make_small_resnet(Bottleneck, [3, 4, 6, 3], num_classes=classes)
    elif args.architecture == 'vgg16':
        net = models.vgg16_bn(weights=None)
        net.features[0] = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        net.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        net.classifier = nn.Linear(512, classes)
    else:
        raise ValueError(f"Unsupported architecture: {args.architecture}")

    net = net.to(device)
    return net


def init_logger(log_file, log_level):
    """初始化日志记录器"""
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG if log_level == 'debug' else logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
