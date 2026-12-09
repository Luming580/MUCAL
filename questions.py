# questions.py (改进版)
import numpy as np
import pickle
import csv
import os
import re
from pathlib import Path
from nltk.corpus import wordnet as wn


def remove_duplicate_rows(Q, costs, clubs=None):
    """去除Q矩阵中的重复行，同时保持对应的costs和clubs"""
    # 将每一行转换为元组以便比较
    unique_rows = set()
    unique_indices = []

    for i, row in enumerate(Q):
        row_tuple = tuple(row)
        if row_tuple not in unique_rows:
            unique_rows.add(row_tuple)
            unique_indices.append(i)

    # 根据唯一索引筛选
    Q_unique = Q[unique_indices]
    costs_unique = costs[unique_indices]

    if clubs is not None:
        clubs_unique = [clubs[i] for i in unique_indices]
        return Q_unique, costs_unique, clubs_unique
    else:
        return Q_unique, costs_unique


def get_concept_depth(synset):
    """获取WordNet概念的深度"""
    if not synset.hypernyms():  # 根节点
        return 0
    return 1 + min(get_concept_depth(h) for h in synset.hypernyms())


def get_concept_cost(synset):
    """
    基于WordNet层级深度计算提问成本
    原则：深度越浅（越抽象）概念成本越低，深度越深（越具体）概念成本越高
    """
    depth = get_concept_depth(synset)
    cost = 1 + depth

    return float(cost)

def get_max_depth_from_synsets(synsets):
    """从一组synset中获取最大深度"""
    max_depth = 0
    for synset in synsets:
        depth = get_concept_depth(synset)
        if depth > max_depth:
            max_depth = depth
    return max_depth


def calculate_discount_method1(synset, max_depth):

    if max_depth == 0:
        return 1.0  # 避免除以0

    depth = get_concept_depth(synset)
    discount = 1.0 - 0.9 * (depth / max_depth)

    # 将折扣限制在[0,1]之间
    discount = max(0.1, min(1.0, discount))

    return discount


# CIFAR 10: all off-the-shelf questions
def cifar10_questions():
    Q = np.diag(np.ones(10, dtype=int))

    # 为每个原子类计算基于深度的成本
    with open('script/data/cifar10/cifar-10-batches-py/batches.meta', 'rb') as f:
        meta = pickle.load(f)

    costs = np.ones(10) * 3.0  # 默认成本

    # 为每个类别计算实际深度成本
    for label_index, label_name in enumerate(meta['label_names']):
        synsets = wn.synsets(label_name, pos='n')
        if synsets:
            # 使用第一个synset计算成本
            cost = get_concept_cost(synsets[0])
            costs[label_index] = cost

    return Q, costs


# CIFAR 10: all questions derived from wordnet with costs
def cifar10_questions_wordnet():
    K = 10
    Q = np.diag(np.ones(K, dtype=int))

    with open('script/data/cifar10/cifar-10-batches-py/batches.meta', 'rb') as f:
        meta = pickle.load(f)

    labels = {}
    clubs = {}

    all_synsets = []
    leaf_counts = {}  # 存储每个节点覆盖的叶子节点数量

    # 首先为原子类计算基于深度的成本
    atomic_costs = np.ones(K) * 3.0
    for label_index, label_name in enumerate(meta['label_names']):
        labels[label_name] = label_index
        synsets = wn.synsets(label_name, pos='n')
        if synsets:
            synset = synsets[0]
            all_synsets.append(synset)
            # 原子类覆盖自己
            leaf_counts[synset.name()] = 1
            cost = get_concept_cost(synsets[0])
            atomic_costs[label_index] = cost

    # 计算最大深度
    max_depth = get_max_depth_from_synsets(all_synsets)

    # 收集超义词（复合类）
    for label_name in meta['label_names']:
        synsets = wn.synsets(label_name, pos='n')
        for synset in synsets:
            paths = synset.hypernym_paths()
            for path in paths:
                for hypernym in path:
                    hypernym_name = hypernym.name()
                    if hypernym_name not in clubs:
                        clubs[hypernym_name] = (set(), hypernym)
                        all_synsets.append(hypernym)
                    clubs[hypernym_name][0].add(label_name)

        # 更新复合类的叶子节点覆盖数量
    for hypernym_name, (label_names, synset) in clubs.items():
        leaf_counts[hypernym_name] = len(label_names)



    costs = atomic_costs.copy()
    Q2 = np.zeros((len(clubs), K), dtype=int)
    hypernym_names = []
    hypernym_costs = []

    for i, (hypernym_name, (label_names, synset)) in enumerate(clubs.items()):
        hypernym_names.append(hypernym_name)
        # 计算该复合类的成本（仅基于深度）
        cost = get_concept_cost(synset)
        hypernym_costs.append(cost)

        for label_name in label_names:
            label_index = labels[label_name]
            Q2[i][label_index] = 1

    # prune Q2
    I = np.where(np.logical_and(Q2.sum(axis=-1) > 1, Q2.sum(axis=-1) < K))
    Q2 = Q2[I[0]]
    hypernym_names = [hypernym_names[i] for i in I[0]]
    hypernym_costs = [hypernym_costs[i] for i in I[0]]

    Q = np.concatenate((Q, Q2))
    costs = np.concatenate((costs, hypernym_costs))
    all_class_names = meta['label_names'] + hypernym_names

    Q, costs, all_class_names = remove_duplicate_rows(Q, costs, all_class_names)

    # 计算折扣系数
    discounts_method1 = np.zeros(len(costs))

    # 为每个类别计算折扣
    for i, class_name in enumerate(all_class_names):
        # 获取对应的synset
        if i < K:  # 原子类
            synsets = wn.synsets(class_name, pos='n')
            if synsets:
                synset = synsets[0]
                leaf_count = 1
            else:
                # 如果没有synset，使用默认值
                synset = None
                leaf_count = 1
        else:  # 复合类
            hypernym_name = class_name
            synset = None
            leaf_count = 0
            # 查找对应的synset
            for h_name, (h_labels, h_synset) in clubs.items():
                if h_name == hypernym_name:
                    synset = h_synset
                    leaf_count = len(h_labels)
                    break

        if synset is None:
            # 如果没有找到synset，使用默认折扣
            discounts_method1[i] = 1
        else:
            # 计算两种方法的折扣
            discounts_method1[i] = calculate_discount_method1(synset, max_depth)

    return Q, costs,discounts_method1


# CIFAR 100: all off-the-shelf questions with costs
def cifar100_questions():
    with open('script/data/cifar100/cifar-100-python/train', 'rb') as f:
        data = pickle.load(f, encoding='bytes')
    coarse_labels = data[b'coarse_labels']
    fine_labels = data[b'fine_labels']
    assert len(coarse_labels) == len(fine_labels)

    K1 = len(np.unique(coarse_labels))
    K2 = len(np.unique(fine_labels))

    Q = np.zeros((K1 + K2, K2), dtype=int)

    # 加载元数据来计算基于深度的成本
    with open('script/data/cifar100/cifar-100-python/meta', 'rb') as f:
        meta = pickle.load(f, encoding='bytes')

    # 为细粒度类别计算基于深度的成本
    fine_costs = np.ones(K2) * 4.0
    for fine_label_index, fine_label_name in enumerate(meta[b'fine_label_names']):
        if isinstance(fine_label_name, bytes):
            fine_label_name = fine_label_name.decode('utf-8')
        synsets = wn.synsets(fine_label_name, pos='n')
        if synsets:
            cost = get_concept_cost(synsets[0])
            fine_costs[fine_label_index] = cost

    # 为粗粒度类别计算基于深度的成本
    coarse_costs = np.ones(K1) * 2.0
    for coarse_label_index, coarse_label_name in enumerate(meta[b'coarse_label_names']):
        if isinstance(coarse_label_name, bytes):
            coarse_label_name = coarse_label_name.decode('utf-8')
        synsets = wn.synsets(coarse_label_name, pos='n')
        if synsets:
            cost = get_concept_cost(synsets[0])
            coarse_costs[coarse_label_index] = cost

    costs = np.concatenate((fine_costs, coarse_costs))

    for i in range(len(coarse_labels)):
        cl, fl = coarse_labels[i], fine_labels[i]
        Q[fl][fl] = 1
        Q[K2 + cl][fl] = 1

    # 去除重复行
    Q, costs = remove_duplicate_rows(Q, costs)

    return Q, costs


def cifar100_questions_wordnet():
    with open('script/data/cifar100/cifar-100-python/train', 'rb') as f:
        data = pickle.load(f, encoding='bytes')

    coarse_labels = data[b'coarse_labels']
    fine_labels = data[b'fine_labels']
    assert len(coarse_labels) == len(fine_labels)

    K1 = len(np.unique(coarse_labels))
    K2 = len(np.unique(fine_labels))

    # 加载元数据
    with open('script/data/cifar100/cifar-100-python/meta', 'rb') as f:
        meta = pickle.load(f, encoding='bytes')

    # 解码标签名称
    fine_label_names = []
    for fine_label_name in meta[b'fine_label_names']:
        if isinstance(fine_label_name, bytes):
            fine_label_name = fine_label_name.decode('utf-8')
        fine_label_names.append(fine_label_name)

    coarse_label_names = []
    for coarse_label_name in meta[b'coarse_label_names']:
        if isinstance(coarse_label_name, bytes):
            coarse_label_name = coarse_label_name.decode('utf-8')
        coarse_label_names.append(coarse_label_name)

    labels = {name: i for i, name in enumerate(fine_label_names)}

    Q_base = np.zeros((K2 + K1, K2), dtype=int)

    for i in range(K2):
        Q_base[i][i] = 1

    for i in range(len(coarse_labels)):
        cl, fl = coarse_labels[i], fine_labels[i]
        Q_base[K2 + cl][fl] = 1

    all_synsets = []
    atomic_costs = np.ones(K2) * 4.0  # 细粒度类成本
    coarse_costs = np.ones(K1) * 2.0  # 粗粒度类成本

    # 为细粒度类计算成本
    for i, label_name in enumerate(fine_label_names):
        synsets = wn.synsets(label_name, pos='n')
        if synsets:
            synset = synsets[0]
            all_synsets.append(synset)
            cost = get_concept_cost(synset)
            atomic_costs[i] = cost

    # 为粗粒度类计算成本
    for i, label_name in enumerate(coarse_label_names):
        synsets = wn.synsets(label_name, pos='n')
        if synsets:
            synset = synsets[0]
            all_synsets.append(synset)
            cost = get_concept_cost(synset)
            coarse_costs[i] = cost

    costs_base = np.concatenate([atomic_costs, coarse_costs])

    # 计算最大深度
    max_depth = get_max_depth_from_synsets(all_synsets)

    # 收集WordNet超类（复合类）
    clubs = {}

    for label_name in fine_label_names:
        synsets = wn.synsets(label_name, pos='n')
        for synset in synsets:
            paths = synset.hypernym_paths()
            for path in paths:
                for hypernym in path:
                    hypernym_name = hypernym.name()
                    if hypernym_name not in clubs:
                        clubs[hypernym_name] = (set(), hypernym)
                    clubs[hypernym_name][0].add(label_name)

    # 创建WordNet问题的Q矩阵
    Q_wn = np.zeros((len(clubs), K2), dtype=int)
    hypernym_names = []
    hypernym_costs = []

    for i, (hypernym_name, (label_names, synset)) in enumerate(clubs.items()):
        hypernym_names.append(hypernym_name)
        cost = get_concept_cost(synset)
        hypernym_costs.append(cost)

        for label_name in label_names:
            label_index = labels[label_name]
            Q_wn[i][label_index] = 1

    I = np.where(np.logical_and(Q_wn.sum(axis=-1) > 1, Q_wn.sum(axis=-1) < K2))
    Q_wn = Q_wn[I[0]]
    hypernym_names = [hypernym_names[i] for i in I[0]]
    hypernym_costs = [hypernym_costs[i] for i in I[0]]

    # 合并所有问题
    Q = np.concatenate([Q_base, Q_wn])
    costs = np.concatenate([costs_base, hypernym_costs])
    all_class_names = fine_label_names + coarse_label_names + hypernym_names

    Q, costs, all_class_names = remove_duplicate_rows(Q, costs, all_class_names)

    discounts_method1 = np.zeros(len(costs))

    clubs_dict = {}
    for hypernym_name, (label_names, synset) in clubs.items():
        clubs_dict[hypernym_name] = (label_names, synset)

    # 为每个类别计算折扣
    for i, class_name in enumerate(all_class_names):
        synset = None

        if i < K2:  # 细粒度类（原子类）
            synsets = wn.synsets(class_name, pos='n')
            if synsets:
                synset = synsets[0]
        elif i < K2 + K1:  # 粗粒度类
            if class_name in coarse_label_names:
                synsets = wn.synsets(class_name, pos='n')
                if synsets:
                    synset = synsets[0]
        else:  # WordNet复合类
            if class_name in clubs_dict:
                synset = clubs_dict[class_name][1]

        if synset is not None:
            discounts_method1[i] = calculate_discount_method1(synset, max_depth)
        else:
            # 如果没有找到synset，使用默认折扣
            discounts_method1[i] = 1

    return Q, costs, discounts_method1


# CIFAR-100 WordNet: load the fixed, preprocessed perturbation artifact.
# Run preprocess_cifar100_wordnet_v2.py once before training. The training process
# must not generate new random swaps/flips, so all methods read the same saved Q.
def _default_cifar100_wordnet_artifact_path():
    candidates = [
        Path("script/data/cifar100/cifar100_wordnet_perturbed.npz"),
        Path(__file__).resolve().parent / "script/data/cifar100/cifar100_wordnet_perturbed.npz",
        Path(__file__).resolve().parent / "data/cifar100/cifar100_wordnet_perturbed.npz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def cifar100_questions_wordnet_preprocessed_path(preprocessed_path=None):
    """Return the fixed perturbed CIFAR-100 question matrix, costs and discounts.

    The output is created by preprocess_cifar100_wordnet_v2.py and is reused verbatim
    for every experiment. This function intentionally does not regenerate noise.
    For the original unperturbed builder, call cifar100_questions_wordnet_original().
    """
    artifact_path = (
        Path(preprocessed_path)
        if preprocessed_path is not None
        else _default_cifar100_wordnet_artifact_path()
    )
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Preprocessed CIFAR-100 WordNet artifact not found: {artifact_path}\n"
            "Run preprocess_cifar100_wordnet_v2.py from the project root first. "
            "The model loader does not generate random perturbations."
        )

    with np.load(artifact_path, allow_pickle=False) as data:
        required = ("Q", "costs", "discounts")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(
                f"Artifact {artifact_path} is missing required arrays: {missing}"
            )
        Q = data["Q"].astype(int, copy=True)
        costs = data["costs"].astype(float, copy=True)
        discounts = data["discounts"].astype(float, copy=True)

    if Q.ndim != 2 or Q.shape[1] != 100:
        raise ValueError(f"Invalid CIFAR-100 Q shape in {artifact_path}: {Q.shape}")
    if len(costs) != Q.shape[0] or len(discounts) != Q.shape[0]:
        raise ValueError(
            f"Q/costs/discounts row mismatch in {artifact_path}: "
            f"Q={Q.shape}, costs={costs.shape}, discounts={discounts.shape}"
        )
    return Q, costs, discounts


# Tiny ImageNet: all questions derived from wordnet with costs
def tinyimagenet200_questions_wordnet():
    K = 200
    Q = np.diag(np.ones(K, dtype=int))

    with open('script/data/tinyimagenet/wnids.txt') as f:
        wnids = [l.split()[0] for l in f]
    synsets = [wn.synset_from_pos_and_offset(wnid[0], int(wnid[1:])) for wnid in wnids]
    meta = {'label_names': [synset.name() for synset in synsets]}

    # 为原子类计算基于深度的成本
    atomic_costs = np.ones(K) * 4.0
    labels = {synset.name(): i for i, synset in enumerate(synsets)}

    # 收集所有synset并计算最大深度
    all_synsets = []
    leaf_counts = {}  # 存储每个节点覆盖的叶子节点数量

    for i, synset in enumerate(synsets):
        cost = get_concept_cost(synset)
        atomic_costs[i] = cost
        all_synsets.append(synset)
        # 原子类覆盖自己
        leaf_counts[synset.name()] = 1

    # 计算最大深度
    max_depth = get_max_depth_from_synsets(all_synsets)

    costs = atomic_costs.copy()

    # 收集超义词（复合类）
    clubs = {}
    for synset in synsets:
        paths = synset.hypernym_paths()
        for path in paths:
            for hypernym in path:
                hypernym_name = hypernym.name()
                if hypernym_name not in clubs:
                    clubs[hypernym_name] = (set(), hypernym)
                    all_synsets.append(hypernym)
                clubs[hypernym_name][0].add(synset.name())

    # 更新复合类的叶子节点覆盖数量
    for hypernym_name, (label_names, synset) in clubs.items():
        leaf_counts[hypernym_name] = len(label_names)

    # 创建WordNet问题的Q矩阵
    Q_wn = np.zeros((len(clubs), K), dtype=int)
    hypernym_names = []
    hypernym_costs = []

    for i, (hypernym_name, (label_names, synset)) in enumerate(clubs.items()):
        hypernym_names.append(hypernym_name)
        cost = get_concept_cost(synset)
        hypernym_costs.append(cost)

        for label_name in label_names:
            label_index = labels[label_name]
            Q_wn[i][label_index] = 1

    # 修剪WordNet问题：排除只覆盖1个类或覆盖所有类的问题
    I = np.where(np.logical_and(Q_wn.sum(axis=-1) > 1, Q_wn.sum(axis=-1) < K))
    Q_wn = Q_wn[I[0]]
    hypernym_names = [hypernym_names[i] for i in I[0]]
    hypernym_costs = [hypernym_costs[i] for i in I[0]]

    # 合并所有问题
    Q = np.concatenate((Q, Q_wn))
    costs = np.concatenate((costs, hypernym_costs))
    all_class_names = meta['label_names'] + hypernym_names

    # 去除重复行
    Q, costs, all_class_names = remove_duplicate_rows(Q, costs, all_class_names)

    # 计算折扣系数
    discounts_method1 = np.zeros(len(costs))

    # 为每个类别计算折扣
    for i, class_name in enumerate(all_class_names):
        # 获取对应的synset
        if i < K:  # 原子类
            # 原子类直接从初始的synsets列表中获取
            synset = synsets[i] if i < len(synsets) else None
            leaf_count = 1
        else:  # 复合类
            hypernym_name = class_name
            synset = None
            leaf_count = 0
            # 查找对应的synset
            for h_name, (h_labels, h_synset) in clubs.items():
                if h_name == hypernym_name:
                    synset = h_synset
                    leaf_count = len(h_labels)
                    break

        if synset is None:
            discounts_method1[i] = 1
        else:
            discounts_method1[i] = calculate_discount_method1(synset, max_depth)

    return Q, costs, discounts_method1


# ImageNet-64 random 100-class subset: WordNet hierarchy and question matrix.
def imagenet64_100_questions_wordnet(data_dir):
    """Build atomic and WordNet-hypernym questions for the selected ImageNet classes.

    Class order is read from selected_classes.csv (new_label order) to match the
    ImageFolder dataset loader. Class folders should contain ImageNet WordNet IDs,
    e.g. n01440764 or a name containing that ID.
    Returns Q, costs, discounts, where Q has shape [num_questions, num_classes].
    """
    root = Path(data_dir)
    csv_path = root / 'selected_classes.csv'
    class_names = []

    if csv_path.is_file():
        with csv_path.open('r', newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        if rows:
            name_candidates = (
                'original_class_folder', 'folder_name', 'class_folder', 'class_name'
            )
            name_key = next((key for key in name_candidates if key in rows[0]), None)
            if name_key is not None:
                if 'new_label' in rows[0]:
                    rows.sort(key=lambda row: int(row['new_label']))
                class_names = [row[name_key].strip() for row in rows if row.get(name_key, '').strip()]

    if not class_names:
        train_dir = root / 'train'
        if not train_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot locate selected_classes.csv or train/ under {root}."
            )
        class_names = sorted(d.name for d in train_dir.iterdir() if d.is_dir())

    if len(class_names) != 100:
        raise ValueError(
            f"Expected 100 class folders in {root}, found {len(class_names)}."
        )

    def folder_to_synset(folder_name):
        # ImageNet folder names often look like n01440764 or 000_n01440764_tench.
        match = re.search(r'n\d{8}', folder_name)
        if match:
            wnid = match.group(0)
            try:
                return wn.synset_from_pos_and_offset('n', int(wnid[1:]))
            except LookupError:
                raise
            except Exception as exc:
                raise ValueError(
                    f"Cannot map folder {folder_name!r} (WNID {wnid}) to NLTK WordNet. "
                    "Check that the NLTK WordNet corpus is installed and the folder ID is valid."
                ) from exc

        # Fallback for folders named with a readable class label rather than a WNID.
        readable = re.sub(r'^\d+[_-]+', '', folder_name).replace('_', ' ').strip()
        synset_candidates = wn.synsets(readable, pos='n') if readable else []
        if synset_candidates:
            return synset_candidates[0]
        raise ValueError(
            f"Cannot map class folder {folder_name!r} to a WordNet synset. "
            "ImageNet-64 folders should retain their n######## WordNet IDs. "
            "If the folders are numeric class IDs, provide a class-ID-to-WNID mapping first."
        )

    try:
        synsets = [folder_to_synset(name) for name in class_names]
    except LookupError as exc:
        raise LookupError(
            "NLTK WordNet corpus is unavailable. Run in Python: "
            "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
        ) from exc

    K = len(synsets)
    atomic_Q = np.eye(K, dtype=np.int32)
    atomic_costs = np.asarray([get_concept_cost(synset) for synset in synsets], dtype=float)
    max_depth = max(get_concept_depth(synset) for synset in synsets)

    # For each WordNet node, record which selected leaf classes descend from it.
    clubs = {}
    for class_idx, synset in enumerate(synsets):
        for path in synset.hypernym_paths():
            for hypernym in path:
                name = hypernym.name()
                if name not in clubs:
                    clubs[name] = (set(), hypernym)
                clubs[name][0].add(class_idx)

    composite_rows = []
    composite_costs = []
    composite_synsets = []
    for hypernym_name, (covered_indices, hypernym_synset) in clubs.items():
        # Keep only useful questions: they cover multiple, but not all, classes.
        if 1 < len(covered_indices) < K:
            row = np.zeros(K, dtype=np.int32)
            row[list(covered_indices)] = 1
            composite_rows.append(row)
            composite_costs.append(get_concept_cost(hypernym_synset))
            composite_synsets.append(hypernym_synset)

    if composite_rows:
        Q = np.concatenate([atomic_Q, np.stack(composite_rows)], axis=0)
        costs = np.concatenate([atomic_costs, np.asarray(composite_costs, dtype=float)])
        row_synsets = list(synsets) + composite_synsets
    else:
        Q = atomic_Q
        costs = atomic_costs
        row_synsets = list(synsets)

    # Remove duplicate coverage patterns while keeping costs/synsets aligned.
    Q, costs, row_synsets = remove_duplicate_rows(Q, costs, row_synsets)
    discounts = np.asarray(
        [calculate_discount_method1(synset, max_depth) for synset in row_synsets],
        dtype=float,
    )

    if Q.ndim != 2 or Q.shape[1] != K or len(costs) != Q.shape[0] or len(discounts) != Q.shape[0]:
        raise RuntimeError(
            f"Invalid ImageNet64 question dimensions: Q={Q.shape}, costs={costs.shape}, "
            f"discounts={discounts.shape}, K={K}"
        )
    if not np.all(np.isfinite(costs)) or np.any(costs <= 0):
        raise RuntimeError("Question costs must be finite positive values.")

    return Q, costs, discounts



# CIFAR-100: CLIP text-embedding hierarchy (方案 A)
def cifar100_questions_embedding(
    data_dir="script/data/cifar100",
    model_name=r"D:\clip-vit-base-patch32",
):
    """Build CIFAR-100 questions from a CLIP-embedding-induced binary hierarchy.

    The import is lazy so existing WordNet-only runs do not need Transformers.
    Returns Q, costs, discounts, matching the interface used by Model.
    """
    try:
        from embedding_hierarchy import cifar100_questions_embedding as _build_questions
    except ImportError as exc:
        raise ImportError(
            "Could not import embedding_hierarchy.py. Keep that file in the project root "
            "and install its dependencies (SciPy, PyTorch, and transformers)."
        ) from exc
    return _build_questions(data_dir=data_dir, model_name=model_name)

# -----------------------------------------------------------------------------
# CIFAR-100: fixed CLIP sample-complexity costs (offline preprocessing)
# -----------------------------------------------------------------------------

def load_cifar100_clip_entropy(entropy_path=None, expected_num_samples=50000):
    """Load the fixed per-image entropy values generated by
    precompute_cifar100_clip_entropy.py.

    The returned array follows the original CIFAR-100 ``train`` pickle order.
    It contains one raw (unnormalized) entropy value per image. The CLIP model
    is not loaded or run during MUCAL training.
    """
    if entropy_path is None:
        entropy_path = Path("script/data/cifar100/cifar100_clip_entropy_train.npz")
    else:
        entropy_path = Path(entropy_path)

    if not entropy_path.is_file():
        raise FileNotFoundError(
            f"CIFAR-100 CLIP entropy file not found: {entropy_path}\n"
            "Run precompute_cifar100_clip_entropy.py once before training."
        )

    with np.load(entropy_path, allow_pickle=False) as data:
        if "entropy" not in data:
            raise KeyError(f"The entropy file {entropy_path} has no 'entropy' array.")
        entropy = np.asarray(data["entropy"], dtype=np.float32)

    if entropy.ndim != 1:
        raise ValueError(
            f"Expected a 1-D CIFAR-100 entropy array, got shape {entropy.shape}."
        )
    if expected_num_samples is not None and len(entropy) != expected_num_samples:
        raise ValueError(
            f"Expected {expected_num_samples} entropy values, got {len(entropy)}. "
            "Check that the file was generated from the CIFAR-100 train split."
        )
    if not np.all(np.isfinite(entropy)):
        raise ValueError("CIFAR-100 CLIP entropy contains NaN or infinite values.")
    if np.any(entropy < -1e-6) or np.any(entropy > np.log(100) + 1e-3):
        raise ValueError(
            "CIFAR-100 CLIP entropy is outside the theoretical range [0, log(100)]."
        )

    return entropy


def add_sample_entropy_to_costs(question_costs, sample_entropy):
    """Add one sample's fixed CLIP entropy to every question's base cost.

    If question_costs[j] = depth(v_j) + 1, this returns
    cost(x_i, v_j) = depth(v_j) + 1 + H_phi(x_i) for the supplied sample.
    The same sample entropy is added to all its candidate questions.
    """
    question_costs = np.asarray(question_costs, dtype=np.float64)
    sample_entropy = float(sample_entropy)
    if not np.isfinite(sample_entropy) or sample_entropy < 0:
        raise ValueError(f"Invalid sample entropy: {sample_entropy}")
    return question_costs + sample_entropy

