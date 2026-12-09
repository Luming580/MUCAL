import os
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import pickle
import csv
from pathlib import Path


class MultiSequenceImageDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform



        # 加载数据
        if 'cifar' in data_dir:
            if split == 'train':
                with open(os.path.join(data_dir, 'train'), 'rb') as f:
                    data_dict = pickle.load(f, encoding='bytes')
            else:
                with open(os.path.join(data_dir, 'test'), 'rb') as f:
                    data_dict = pickle.load(f, encoding='bytes')

            self.data = data_dict[b'data']
            self.labels = data_dict[b'labels'] if b'labels' in data_dict else data_dict[b'fine_labels']

            # 重塑数据为图像格式
            self.data = self.data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

        elif 'tinyimagenet200' in data_dir:
            # 读取所有类别（wnids.txt）
            wnids_path = os.path.join(data_dir, 'wnids.txt')
            with open(wnids_path, 'r') as f:
                classes = [line.strip() for line in f]
            self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

            # TinyImageNet200 数据加载
            if split == 'train':
                data_path = os.path.join(data_dir, 'train')
            elif split == 'val':  # 新增：专门处理验证集
                data_path = os.path.join(data_dir, 'val')
            else:  # test
                data_path = os.path.join(data_dir, 'test')

            self.data = []
            self.labels = []

            # 读取图像和标签
            if split == 'train':
                for class_name in self.class_to_idx:
                    class_path = os.path.join(data_path, class_name, 'images')
                    if os.path.exists(class_path):
                        for img_file in os.listdir(class_path):
                            if img_file.lower().endswith(('.jpeg', '.jpg', '.png')):
                                img_path = os.path.join(class_path, img_file)
                                self.data.append(img_path)
                                self.labels.append(self.class_to_idx[class_name])

            elif split == 'val':  # 新增：验证集加载逻辑
                # 验证集：所有图像在 images 文件夹，标签在 val_annotations.txt
                images_dir = os.path.join(data_path, 'images')
                annotations_file = os.path.join(data_path, 'val_annotations.txt')

                # 读取验证集标注
                img_to_class = {}
                with open(annotations_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            img_to_class[parts[0]] = parts[1]

                # 收集验证集数据
                for img_file in os.listdir(images_dir):
                    if img_file.lower().endswith(('.jpeg', '.jpg', '.png')):
                        img_path = os.path.join(images_dir, img_file)
                        class_name = img_to_class.get(img_file, '')
                        if class_name in self.class_to_idx:
                            self.data.append(img_path)
                            self.labels.append(self.class_to_idx[class_name])

            else:  # test
                # 测试集：这里可以保留原来的逻辑，但通常测试集没有公开标签
                images_dir = os.path.join(data_path, 'images')
                # 测试集可能没有标签，这里假设没有标签，标签设为-1
                for img_file in os.listdir(images_dir):
                    if img_file.lower().endswith(('.jpeg', '.jpg', '.png')):
                        img_path = os.path.join(images_dir, img_file)
                        self.data.append(img_path)
                        self.labels.append(-1)  # 测试集没有标签

        # 其他数据集可以在这里添加

        self.seq = list(range(len(self.data)))
        self.cur = 0

    # def add(self, name, seq, cur):
    #     self.names.add(name)
    #     self.seqs[name] = seq
    #     self.curs[name] = cur


    def __len__(self):
        return len(self.seq) - self.cur

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError

        actual_idx = self.seq[self.cur + idx]
        # 处理图像数据
        if 'tinyimagenet200' in self.data_dir:
            # TinyImageNet200: 从文件路径加载图像
            img_path = self.data[actual_idx]
            img = Image.open(img_path).convert('RGB')
        else:
            # CIFAR: 从数组加载图像
            img = self.data[actual_idx]
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)

        label = self.labels[actual_idx]

        # 应用变换（如果存在）
        if self.transform:
            img = self.transform(img)
        else:
            # 如果没有变换，至少转换为张量
            img = transforms.ToTensor()(img)

        return img, label, actual_idx



class ImageFolderMultiSequenceDataset(MultiSequenceImageDataset):
    """ImageFolder dataset with the sequence API used by the active-learning code.

    Expected layout:
        root/train/<class-folder>/*.png
        root/val/<class-folder>/*.png
        root/test/<class-folder>/*.png  (optional)

    If selected_classes.csv exists, its new_label column defines class order so
    that labels match the class subset selected by the preprocessing script.
    """
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = str(data_dir)
        self.split = split
        self.transform = transform
        self.classes = self._read_class_order()
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        split_dir = self._resolve_split_dir(split)
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot find split directory for split={split!r}: {split_dir}. "
                f"Expected {self.data_dir}/train and {self.data_dir}/val."
            )

        self.data = []
        self.labels = []
        missing = []
        for class_name in self.classes:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                if split == 'train':
                    missing.append(class_name)
                continue
            for img_path in sorted(class_dir.rglob('*')):
                if img_path.is_file() and img_path.suffix.lower() in self.IMAGE_EXTENSIONS:
                    self.data.append(str(img_path))
                    self.labels.append(self.class_to_idx[class_name])

        if missing:
            preview = ', '.join(missing[:10])
            raise RuntimeError(
                f"The train split is missing {len(missing)} selected class folders: {preview}. "
                "Check that SOURCE_DIR/OUTPUT_DIR point to the completed 100-class subset."
            )
        if not self.data:
            raise RuntimeError(
                f"No image files found in split {split!r} under {split_dir}. "
                "Supported formats: jpg/jpeg/png/bmp/webp/tif/tiff."
            )

        # These fields are required by the inherited active-learning sequence API.

        self.seq = list(range(len(self.data)))
        self.cur = 0

    def _resolve_split_dir(self, split):
        root = Path(self.data_dir)
        candidates = {
            'train': ['train'],
            'val': ['val', 'validation', 'test'],
            'validation': ['validation', 'val', 'test'],
            'test': ['test', 'validation', 'val'],
        }.get(split, [split])
        for candidate in candidates:
            path = root / candidate
            if path.is_dir():
                return path
        return root / candidates[0]

    def _read_class_order(self):
        root = Path(self.data_dir)
        csv_path = root / 'selected_classes.csv'
        if csv_path.is_file():
            with csv_path.open('r', newline='', encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            if rows:
                # Format emitted by extract_imagenet64_random100.py:
                # new_label, original_class_folder
                label_key = 'new_label' if 'new_label' in rows[0] else None
                name_candidates = (
                    'original_class_folder', 'folder_name', 'class_folder', 'class_name'
                )
                name_key = next((key for key in name_candidates if key in rows[0]), None)
                if name_key is not None:
                    if label_key is not None:
                        rows.sort(key=lambda row: int(row[label_key]))
                    names = [row[name_key].strip() for row in rows if row.get(name_key, '').strip()]
                    if names:
                        return names

        # Fallback: infer order from the train directory's class folders.
        train_dir = root / 'train'
        if not train_dir.is_dir():
            train_dir = root / 'training'
        if not train_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot find {root / 'selected_classes.csv'} or a train/ directory."
            )
        return sorted(d.name for d in train_dir.iterdir() if d.is_dir())

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError
        actual_idx = self.seq[self.cur + idx]
        img = Image.open(self.data[actual_idx]).convert('RGB')
        label = int(self.labels[actual_idx])
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, label, actual_idx

def get_train_aug(data_shape, mean_rgb, std_rgb, args):
    """创建数据增强变换"""

    # ImageNet-64 random 100-class subset: preserve 64x64 input resolution.
    if getattr(args, 'name', '') in ('imagenet64_100', 'imagenet64'):
        size = int(data_shape[1]) if len(data_shape) > 1 else 64
        augmentations = []
        if getattr(args, 'rand_resize', False):
            augmentations.append(transforms.RandomResizedCrop(size))
        elif getattr(args, 'rand_crop', True):
            augmentations.append(transforms.RandomCrop(size, padding=4))
        if getattr(args, 'rand_mirror', True):
            augmentations.append(transforms.RandomHorizontalFlip())
        if getattr(args, 'rand_gray', False):
            augmentations.append(transforms.RandomGrayscale(p=0.05))
        if getattr(args, 'color_jittering', False):
            augmentations.append(transforms.ColorJitter(
                brightness=0.125, contrast=0.125, saturation=0.125
            ))
        augmentations.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean_rgb, std=std_rgb),
        ])
        return transforms.Compose(augmentations)

    # TinyImageNet200 的数据增强
    if 'tinyimagenet200' in getattr(args, 'name', ''):
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(64),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean_rgb, std=std_rgb),
        ])
        return transform_train

    augmentations = []

    if args.rand_resize:
        augmentations.append(transforms.RandomResizedCrop(data_shape[1]))

    if args.rand_crop:
        augmentations.append(transforms.RandomCrop(data_shape[1], padding=4))

    if args.rand_mirror:
        augmentations.append(transforms.RandomHorizontalFlip())

    if args.rand_gray:
        augmentations.append(transforms.RandomGrayscale(p=0.05))

    if args.color_jittering:
        augmentations.append(transforms.ColorJitter(brightness=0.125, contrast=0.125, saturation=0.125))

    augmentations.append(transforms.ToTensor())
    augmentations.append(transforms.Normalize(mean=mean_rgb, std=std_rgb))

    if args.pca_noise:
        # PCA噪声在PyTorch中没有直接对应，可以自定义实现
        pass

    # 确保数据预处理一致
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    return transform_train


def get_val_aug(data_shape, mean_rgb, std_rgb):
    """创建验证集变换"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

# 修复验证集变换 - 使用正确的参数
def get_tinyimagenet_val_aug(data_shape, mean_rgb, std_rgb):
    """TinyImageNet专用的验证集变换"""
    return transforms.Compose([
        transforms.Resize(64),  # 确保统一尺寸
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_rgb, std=std_rgb),
    ])

def compute_mean_std(dataset, logger):
    """计算数据集的均值和标准差"""
    logger.info("Computing mean and std...")
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)

    mean = 0.
    std = 0.
    nb_samples = 0.

    for data, _, _ in loader:
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        nb_samples += batch_samples

    mean /= nb_samples
    std /= nb_samples

    return mean.numpy(), std.numpy()


def cifar10_iterator(args, logger):
    assert args.name == 'cifar10'

    train_size = 50000
    classes = 10

    data_shape = (3, 32, 32) if len(args.data_shape) == 0 else tuple(args.data_shape)
    batch_size = args.batch_size

    # 创建数据集
    train_dataset = MultiSequenceImageDataset(args.data_dir, 'train')
    val_dataset = MultiSequenceImageDataset(args.data_dir, 'test')

    # 计算均值和标准差
    mean_rgb, std_rgb = compute_mean_std(train_dataset, logger)

    # 创建数据增强
    train_aug = get_train_aug(data_shape, mean_rgb, std_rgb, args)
    val_aug = get_val_aug(data_shape, mean_rgb, std_rgb)

    # 应用变换
    train_dataset.transform = train_aug
    val_dataset.transform = val_aug

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    return train_loader, val_loader, classes, train_size


def cifar100_iterator(args, logger):
    assert args.name == 'cifar100'

    train_size = 50000
    classes = 100

    data_shape = (3, 32, 32) if len(args.data_shape) == 0 else tuple(args.data_shape)
    batch_size = args.batch_size

    # 创建数据集
    train_dataset = MultiSequenceImageDataset(args.data_dir, 'train')
    val_dataset = MultiSequenceImageDataset(args.data_dir, 'test')

    # 计算均值和标准差
    mean_rgb, std_rgb = compute_mean_std(train_dataset, logger)

    # 创建数据增强
    train_aug = get_train_aug(data_shape, mean_rgb, std_rgb, args)
    val_aug = get_val_aug(data_shape, mean_rgb, std_rgb)

    # 应用变换
    train_dataset.transform = train_aug
    val_dataset.transform = val_aug

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    return train_loader, val_loader, classes, train_size


def tinyimagenet200_iterator(args, logger):
    assert args.name == 'tinyimagenet200'

    train_size = 100000
    classes = 200

    data_shape = (3, 64, 64) if len(args.data_shape) == 0 else tuple(args.data_shape)
    batch_size = args.batch_size

    # 创建数据集 - 修改这里：验证集使用 'val' 而不是 'test'
    train_dataset = MultiSequenceImageDataset(args.data_dir, 'train')
    val_dataset = MultiSequenceImageDataset(args.data_dir, 'val')


    # 使用已知的 TinyImageNet 均值和标准差（避免计算）
    mean_rgb = [0.4802, 0.4481, 0.3975]
    std_rgb = [0.2302, 0.2265, 0.2262]
    # # 计算均值和标准差
    # mean_rgb, std_rgb = compute_mean_std(train_dataset, logger)

    # 创建数据增强
    train_aug = get_train_aug(data_shape, mean_rgb, std_rgb, args)
    val_aug = get_tinyimagenet_val_aug(data_shape, mean_rgb, std_rgb)

    # 应用变换
    train_dataset.transform = train_aug
    val_dataset.transform = val_aug

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )



    return train_loader, val_loader, classes, train_size








def imagenet64_100_iterator(args, logger):
    """Data loaders for the locally generated ImageNet-64 random-100 subset."""
    assert args.name in ('imagenet64_100', 'imagenet64')

    data_shape = tuple(args.data_shape) if getattr(args, 'data_shape', None) else (3, 64, 64)
    if len(data_shape) != 3 or data_shape[0] != 3 or data_shape[1:] != (64, 64):
        raise ValueError(
            f"ImageNet-64-100 expects --data-shape 3 64 64, got {data_shape}. "
            "The dataset loader deliberately does not resize images silently."
        )

    train_dataset = ImageFolderMultiSequenceDataset(args.data_dir, split='train')
    val_dataset = ImageFolderMultiSequenceDataset(args.data_dir, split='val')

    if train_dataset.classes != val_dataset.classes:
        raise RuntimeError(
            "Train/validation class mappings differ. Ensure selected_classes.csv is in "
            "the dataset root and both splits contain the same selected class folders."
        )

    classes = len(train_dataset.classes)
    if classes != 100:
        raise ValueError(
            f"Expected 100 selected classes, but found {classes}. "
            "Check selected_classes.csv and the train directory."
        )

    # Standard ImageNet normalization is used for the downsampled ImageNet images.
    mean_rgb = (0.485, 0.456, 0.406)
    std_rgb = (0.229, 0.224, 0.225)
    train_dataset.transform = get_train_aug(data_shape, mean_rgb, std_rgb, args)
    val_dataset.transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_rgb, std=std_rgb),
    ])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(str(args.device).startswith('cuda')),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(str(args.device).startswith('cuda')),
    )

    train_size = len(train_dataset)
    logger.info(
        "ImageNet64-100 loaded: classes=%d, train=%d, val=%d, input=%s",
        classes, len(train_dataset), len(val_dataset), data_shape
    )
    if len(val_dataset) == 0:
        raise RuntimeError("The validation split is empty. Check the output dataset directory.")
    return train_loader, val_loader, classes, train_size

