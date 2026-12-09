import random
from model import Model
from config import parse_args
from script.prepare_data import *
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

if __name__ == '__main__':
    args = parse_args()
    print(args)
    # 设置随机种子
    for seed in [42]:
        args.random_seed = seed
        args.np_random_seed = seed

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model = Model(args)
        model.work()

