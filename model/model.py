import random
import datetime
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from configs.init import init_network, init_logger, reinit_network
from configs.questions import *
from heapq import *

import numpy as np
from sklearn.cluster import KMeans

from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import cdist
# from vagery import VaGeRy
import torch, torch.nn as nn, torch.nn.functional as F
from torch.distributions import Categorical


class GPSurrogate:
    """GP surrogate for active sample selection (GPAL 2024).

    Uses a product kernel over (penultimate features, predicted
    probabilities), picks points maximising a combination of
    influence (u1, global GP variance reduction) and uncertainty
    (u2, predictive entropy / GP variance), weighted by current
    validation accuracy.
    """

    def __init__(self, n_classes, n_basis=500, sigma_noise=1e-10):
        self.K = n_basis
        self.n_classes = n_classes
        self.sigma_noise = sigma_noise
        self.sigma_x = None
        self.sigma_f = float(n_classes)

    def compute_kernel(self, X1, P1, X2, P2):
        if self.sigma_x is None:
            raise ValueError("sigma_x not initialized")
        dist_x = cdist(X1, X2, metric='sqeuclidean')
        k_x = np.exp(-dist_x / self.sigma_x)
        dist_y = cdist(P1, P2, metric='sqeuclidean')
        k_y = np.exp(-dist_y / self.sigma_f)
        return k_x * k_y

    def fit_and_select(self, labeled_feats, labeled_probs,
                       unlabeled_feats, unlabeled_probs,
                       n_select, current_acc):
        X_lab = labeled_feats.cpu().numpy()
        P_lab = labeled_probs.cpu().numpy()
        X_unlab = unlabeled_feats.cpu().numpy()
        P_unlab = unlabeled_probs.cpu().numpy()

        N_unlab = len(X_unlab)
        if N_unlab <= n_select:
            return list(range(N_unlab))

        all_X = np.concatenate([X_lab, X_unlab], axis=0)
        perm = np.random.permutation(len(all_X))[:2000]
        avg_dist = np.mean(cdist(all_X[perm], all_X[perm], 'euclidean'))
        self.sigma_x = 0.5 * avg_dist

        kmeans = KMeans(n_clusters=self.K, n_init=1, max_iter=20)
        kmeans.fit(all_X)
        U = kmeans.cluster_centers_
        V = np.random.rand(self.K, self.n_classes)
        V = V / V.sum(axis=1, keepdims=True)

        K_PP = self.compute_kernel(U, V, U, V) + 1e-6 * np.eye(self.K)
        K_PP_inv = np.linalg.pinv(K_PP)

        K_XP_lab = self.compute_kernel(X_lab, P_lab, U, V)
        K_XP_unlab = self.compute_kernel(X_unlab, P_unlab, U, V)

        term = (1.0 / self.sigma_noise) * (K_XP_lab.T @ K_XP_lab)
        Q = K_PP + term
        Q_inv = np.linalg.pinv(Q)

        selected_indices = []
        candidates = np.ones(N_unlab, dtype=bool)

        ent_nn = -np.sum(P_unlab * np.log(P_unlab + 1e-10), axis=1)
        P_ft = current_acc / 100.0

        for _ in range(n_select):
            k_i = K_XP_unlab[candidates]
            term_diff = K_PP_inv - Q_inv
            quad_term = np.sum(k_i @ term_diff * k_i, axis=1)
            gp_vars = 1.0 - quad_term
            gp_vars = np.clip(gp_vars, 1e-9, None)

            u2 = ent_nn[candidates] * np.log(gp_vars + 1.0)

            H = K_XP_unlab @ Q_inv
            H_cand = H[candidates]
            if len(H) > 1000:
                indices_eval = np.random.choice(len(H), 1000, replace=False)
                H_eval = H[indices_eval]
            else:
                H_eval = H

            k_cand = K_XP_unlab[candidates]
            interactions = H_eval @ k_cand.T
            u1 = np.sum(interactions ** 2, axis=0) / (
                self.sigma_noise + np.sum(H_cand * k_cand, axis=1))

            if u1.std() > 1e-9:
                u1 = (u1 - u1.mean()) / u1.std()
            if u2.std() > 1e-9:
                u2 = (u2 - u2.mean()) / u2.std()

            u_total = (1 - P_ft) * u1 + P_ft * u2

            best_rel_idx = np.argmax(u_total)
            current_indices = np.where(candidates)[0]
            best_abs_idx = current_indices[best_rel_idx]
            selected_indices.append(best_abs_idx)

            k_new = K_XP_unlab[best_abs_idx:best_abs_idx + 1].T
            v = Q_inv @ k_new
            denom = self.sigma_noise + (k_new.T @ v).item()
            Q_inv = Q_inv - (v @ v.T) / denom

            candidates[best_abs_idx] = False

        return selected_indices


def loss_func(output, annotation):
    """Compute the loss function"""
    pr = torch.softmax(output, dim=-1)
    # Apply stricter numerical stability handling
    pr = torch.clamp(pr, min=1e-8, max=1.0 - 1e-8)
    # Use a more numerically stable calculation
    target_probs = torch.sum(pr * annotation, dim=-1)
    loss = -torch.log(target_probs)
    return loss.mean()

class ZVAE(nn.Module):
    """简单 CNN-VAE 用于 CIFAR-10  32×32"""
    def __init__(self, z_dim=128, nc=3):
        super().__init__()
        self.z_dim = z_dim
        # encoder
        self.enc = nn.Sequential(
            nn.Conv2d(nc, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, 2*z_dim)  # μ, logσ
        )
        # decoder  (仅用于重构正则，可删)
        self.dec = nn.Sequential(
            nn.Linear(z_dim, 128), nn.ReLU(),
            nn.Unflatten(1, (128, 1, 1)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, nc, 4, 2, 1)
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = h.chunk(2, dim=1)
        logvar = torch.clamp(logvar, -10, 10)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar


# ---------- 2. Memory & Receptance MLP ----------
class MLP(nn.Module):
    def __init__(self, d_in, d_out, d_h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_h), nn.ReLU(),
            nn.Linear(d_h, d_h), nn.ReLU(),
            nn.Linear(d_h, d_out)   # ← 输出 Δlogits
        )
    def forward(self, w):
        return self.net(w)


# ---------- 3. VaGeRy 总控 ----------
class VaGeRy:
    def __init__(self, num_class=10, z_dim=128, device='cuda'):
        self.device = device
        self.num_class = num_class
        self.vae = ZVAE(z_dim).to(device)
        self.memory_mlp = MLP(z_dim, num_class).to(device)
        self.recept_mlp = MLP(z_dim, num_class).to(device)
        self.opt_vae = torch.optim.Adam(self.vae.parameters(), lr=1e-3)
        self.opt_mem = torch.optim.Adam(self.memory_mlp.parameters(), lr=1e-3)
        self.opt_rec = torch.optim.Adam(self.recept_mlp.parameters(), lr=1e-3)

        # 历史模型 EMA 概率  (用于 UCR/FR)
        self.ema_prob = torch.ones(1, num_class).to(device) / num_class
        self.momentum = 0.9

    # ====== 潜变量 + 偏差变量 w ======
    def get_z_w(self, x):
        z, mu, logvar = self.vae(x)
        z_tilde = mu.detach()          # 近似总体先验
        w = z - z_tilde
        return z, w

    # ====== Memory 阶段：在无标数据上训练 Memory MLP ======
    def memory_step(self, model, ul_loader):
        model.eval()
        self.vae.train()
        self.memory_mlp.train()
        for xu, *_ in ul_loader:
            xu = xu.to(self.device)
            zu, wu = self.get_z_w(xu)
            with torch.no_grad():
                out = model(xu)
                logits = out[0] if isinstance(out, tuple) else out
                prob = F.softmax(logits, dim=1)
                self.ema_prob = self.momentum * self.ema_prob + (1-self.momentum)*prob.mean(0, keepdim=True)

            # 修正概率  ȳ = MLP(w) + ŷ
            delta = self.memory_mlp(wu)
            delta = torch.clamp(delta, -5, 5)
            rect_prob = F.softmax(logits + delta, dim=1)
            rect_prob = torch.nan_to_num(rect_prob, nan=1e-8)
            rect_prob = rect_prob / rect_prob.sum(dim=1, keepdim=True)

            # UCR  +  FR
            eps_u, eps_f = 0.05, 0.05
            H_rect   = Categorical(rect_prob).entropy()
            H_ema    = Categorical(self.ema_prob.expand_as(rect_prob)).entropy()
            ucr_loss = F.relu(H_ema - H_rect - eps_u).mean()

            fluct = torch.var(rect_prob - self.ema_prob.expand_as(rect_prob), dim=1).mean()
            fr_loss  = F.relu(fluct - eps_f).mean()

            loss = ucr_loss + fr_loss
            self.opt_vae.zero_grad()
            self.opt_mem.zero_grad()
            loss.backward()
            self.opt_vae.step()
            self.opt_mem.step()

    # ====== Receptance 阶段：把修正信号注入主模型 ======
    def receptance_step(self, model, loss_fn, loader):
        model.train()
        self.vae.eval()
        self.recept_mlp.eval()
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            z, w = self.get_z_w(x)
            with torch.no_grad():
                delta = self.recept_mlp(w)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            rect_logits = logits + delta
            ce_loss = loss_fn(rect_logits, y)
            ce_loss.backward()
            # 主模型 optimizer 在外面 step()

    # ====== 选样本：返回修正后的 Entropy ======
    def get_rectified_entropy(self, model, ul_loader):
        model.eval()
        self.vae.eval()
        self.recept_mlp.eval()
        entropy_list = []
        with torch.no_grad():
            for x, *_ in ul_loader:
                x = x.to(self.device)
                z, w = self.get_z_w(x)
                delta = self.recept_mlp(w)
                out = model(x)
                logits = (out[0] if isinstance(out, tuple) else out) + delta
                prob = F.softmax(logits, dim=1)
                ent = -(prob * torch.log(prob+1e-8)).sum(1)
                entropy_list.append(ent.cpu())
        return torch.cat(entropy_list, 0)


class Model():
    def __init__(self, args):
        self.args = args
        self.model_dir = args.model_dir
        self.param_dir = os.path.join(self.model_dir, 'params')
        self.tag = datetime.datetime.now().strftime('training_%Y_%m_%d_%H_%M_%S')
        self.log_dir = os.path.join(self.model_dir, 'logs')
        self.log_file = os.path.join(self.log_dir, self.tag + '.log')
        self.anno_dir = os.path.join(self.model_dir, 'annotations')
        self.book_file = os.path.join(self.anno_dir, self.tag + '.csv')

        for d in (self.model_dir, self.log_dir, self.param_dir, self.anno_dir):
            if not os.path.exists(d):
                os.makedirs(d)

        self.logger = init_logger(self.log_file, args.log_level)

        # Set the computation device
        self.device = torch.device(args.device)
        self.logger.info(f"Using device: {self.device}")

        # Load the dataset
        self.dataset = args.name
        # Load questions and costs
        if self.dataset == 'cifar10':
            from configs.iters import cifar10_iterator
            self.train_loader, self.val_loader, self.K, self.N = cifar10_iterator(args, self.logger)
            if args.question_set == 'wordnet':
                self.Q, self.costs, self.discounts = cifar10_questions_wordnet()
                self.logger.info(self.Q)
                self.logger.info(self.costs)
                self.logger.info(self.Q.shape)
                self.logger.info(self.discounts)
            else:
                self.Q, self.costs = cifar10_questions()
                self.discounts = np.ones(len(self.costs), dtype=np.float32)

        elif self.dataset == 'cifar100':
            from configs.iters import cifar100_iterator
            self.train_loader, self.val_loader, self.K, self.N = cifar100_iterator(args, self.logger)
            if args.question_set == 'wordnet':
                self.Q, self.costs, self.discounts = cifar100_questions_wordnet()
                self.logger.info(self.costs)
                self.logger.info(self.Q.shape)
                self.logger.info(self.discounts)
            elif args.question_set == 'wordnet_perturbed':
                self.Q, self.costs, self.discounts = cifar100_questions_wordnet_preprocessed_path()
                self.logger.info(self.costs)
                self.logger.info(self.Q.shape)
                self.logger.info(self.discounts)
            elif args.question_set == 'embedding':
                self.Q, self.costs, self.discounts = cifar100_questions_embedding(args.data_dir)
                self.logger.info(
                    'CIFAR-100 CLIP-embedding questions: Q shape=%s, classes=%d, questions=%d',
                    self.Q.shape, self.K, self.Q.shape[0]
                )
                self.logger.info(
                    'CIFAR-100 embedding question costs range: %.3f - %.3f',
                    float(np.min(self.costs)), float(np.max(self.costs))
                )
                self.logger.info(
                    'CIFAR-100 embedding discounts range: %.3f - %.3f',
                    float(np.min(self.discounts)), float(np.max(self.discounts))
                )
                self.logger.info(self.costs)
                self.logger.info(self.discounts)
            else:
                self.Q, self.costs = cifar100_questions()
                # The baseline question set has no hierarchy-derived discounts.
                self.discounts = np.ones(len(self.costs), dtype=np.float32)

            # Check that the generated question matrix matches the dataset class order.
            if self.Q.ndim != 2 or self.Q.shape[1] != self.K:
                raise ValueError(
                    f'Question matrix has shape {self.Q.shape}, but dataset has {self.K} classes.'
                )
            if len(self.costs) != self.Q.shape[0] or len(self.discounts) != self.Q.shape[0]:
                raise ValueError(
                    'Question matrix, costs, and discounts must have the same number of rows: '
                    f'Q={self.Q.shape}, costs={len(self.costs)}, discounts={len(self.discounts)}.'
                )
        elif self.dataset == 'tinyimagenet200':
            from configs.iters import tinyimagenet200_iterator
            self.train_loader, self.val_loader, self.K, self.N = tinyimagenet200_iterator(args, self.logger)
            if args.question_set == 'wordnet':
                self.Q, self.costs, self.discounts = tinyimagenet200_questions_wordnet()
                self.logger.info(self.costs)
                self.logger.info(self.Q.shape)
                self.logger.info(self.discounts)
            else:
                raise Exception('TinyImageNet has to use wordnet as hierarchy')
        elif self.dataset in ('imagenet64_100', 'imagenet64'):
            from configs.iters import imagenet64_100_iterator
            self.train_loader, self.val_loader, self.K, self.N = imagenet64_100_iterator(args, self.logger)
            if args.question_set == 'wordnet':
                self.Q, self.costs, self.discounts = imagenet64_100_questions_wordnet(args.data_dir)
                self.logger.info(
                    'ImageNet64-100 questions: Q shape=%s, classes=%d, questions=%d',
                    self.Q.shape, self.K, self.Q.shape[0]
                )
                self.logger.info('ImageNet64-100 question costs range: %.3f - %.3f',
                                 float(np.min(self.costs)), float(np.max(self.costs)))
            else:
                raise Exception('ImageNet64-100 requires question_set=wordnet')
        else:
            raise NotImplementedError('%s is not supported' % self.dataset)

        # Initialize the networks
        self.net = init_network(self.K, self.device, self.args)
        self.cnet = init_network(self.K, self.device, self.args)

        # Set the optimizer
        if args.optimizer == 'sgd':
            self.optimizer = optim.SGD(
                self.net.parameters(),
                lr=args.learning_rate,
                momentum=args.momentum,
                weight_decay=args.weight_decay
            )
        elif args.optimizer == 'adam':
            self.optimizer = optim.Adam(
                self.net.parameters(),
                lr=args.learning_rate,
                betas=(args.beta1, args.beta2),
                weight_decay=args.weight_decay
            )

        # Gradient clipping
        self.clip_gradient = 2.0

        # Initialize training annotations
        self.train_annotation = np.ones((self.N, self.K), dtype=bool)
        self.train_annotation_sum = np.full((self.N), self.K, dtype=float)
        self.train_prior = np.full((self.N, self.K), 1.0 / self.K)
        self.train_label = np.zeros(self.N, dtype=int)

        # Retrieve all training labels
        for i, (_, labels, indices) in enumerate(self.train_loader):
            self.train_label[indices.numpy()] = labels.numpy()

        # Optional: use offline precomputed CLIP entropy as fixed sample complexity.
        # Disabled by default; the original costs are retained when this option is not set.
        self.use_clip_entropy = bool(getattr(args, 'use_clip_entropy', False))
        self.clip_entropy_path = getattr(
            args,
            'clip_entropy_path',
            os.path.join('../dataset', 'cifar100', 'cifar100_clip_entropy_train.npz')
        )
        self.clip_entropy = None

        if self.use_clip_entropy:
            if self.dataset != 'cifar100':
                raise ValueError(
                    'CLIP sample entropy is currently supported only for CIFAR-100.'
                )
            self.clip_entropy = self._load_clip_entropy(self.clip_entropy_path)
            self.logger.info(
                'CLIP sample entropy enabled: path=%s, samples=%d, range=[%.6f, %.6f]',
                self.clip_entropy_path,
                len(self.clip_entropy),
                float(np.min(self.clip_entropy)),
                float(np.max(self.clip_entropy))
            )
        else:
            self.logger.info('CLIP sample entropy disabled; using original question costs.')

        # Added at the end of the __init__ method
        self.asked_pairs = set()  # Store queried (sample index, question index) pairs
        self.eps = 1e-8  # Numerical stability threshold

        # Basic iterator settings
        self.batch_size = args.batch_size

        self.learning_rate = args.learning_rate
        self.logger.info('self.learning_rate')

        # Query parameters
        self.feedback_type = args.feedback_type
        self.logger.info('self.feedback_type')
        self.logger.info(self.feedback_type)
        self.active_instance = args.active_instance
        self.logger.info('self.active_instance')
        self.logger.info(self.active_instance)
        self.least_confident = args.least_confident
        self.logger.info('self.least_confident')
        self.logger.info(self.least_confident)
        self.entropy = args.entropy
        self.logger.info('self.entropy')
        self.logger.info(self.entropy)
        self.MS = args.MS
        self.logger.info('self.MS')
        self.logger.info(self.MS)
        self.ent_gradnorm = args.ent_gradnorm
        self.logger.info('self.ent_gradnorm')
        self.logger.info(self.ent_gradnorm)
        self.gpal = args.gpal
        self.logger.info('self.gpal')
        self.logger.info(self.gpal)
        self.joda = args.joda
        self.logger.info('self.joda')
        self.logger.info(self.joda)
        self.vagery_active = args.vagery
        self.logger.info('self.vagery')
        self.logger.info(self.vagery_active)
        self.REFINE = args.REFINE
        self.logger.info('self.REFINE')
        self.logger.info(self.REFINE)

        self.active_question = args.active_question
        self.logger.info('self.active_question')
        self.logger.info(self.active_question)
        self.total_money = args.total_money
        self.logger.info('self.total_money')
        self.logger.info(self.total_money)#Total actual annotation-cost budget across all rounds
        self.score_rule = args.score_rule
        self.logger.info('self.score_rule')
        self.logger.info(self.score_rule)
        self.ifcost = args.ifcost
        self.logger.info('self.ifcost')
        self.logger.info(self.ifcost)
        self.ifdiscount = args.ifdiscount
        self.logger.info('self.ifdiscount')
        self.logger.info(self.ifdiscount)
        self.round_budget_cost = args.round_budget_cost
        self.logger.info('self.round_budget_cost')
        self.logger.info(self.round_budget_cost)# Actual annotation-cost budget for one round


        self.uncertainty = args.uncertainty
        self.logger.info('self.uncertainty')
        self.logger.info(self.uncertainty)
        self.hybrid_mode = args.hybrid_mode
        self.logger.info('self.hybrid_mode')
        self.logger.info(self.hybrid_mode)
        self.decay_alpha = args.decay_alpha
        self.logger.info('self.decay_alpha')
        self.logger.info(self.decay_alpha)



        self.total_cost = 0

        self.sample_entropy = None  # Store the entropy of each sample

        self.asked_per_sample = [set() for _ in range(self.N)]  # Set of question indices already asked for each sample

        # Joda coverage SA cache
        self.SA_cache = {}
        self.joda_weight = (0.5, 0.5)
        self.joda_std = (1.0, 1.0)

        # Optimization parameters
        self.optimize_from_scratch = args.optimize_from_scratch
        self.max_optimize_epoch = args.max_optimize_epoch
        self.min_optimize_epoch = args.min_optimize_epoch
        self.reinit_round = args.reinit_round

        # Cost tracking variables
        self.total_actual_cost = 0  # Total actual cost (based on question costs)
        self.cost_history = []  # Record the cost for each round
        self.cumulative_costs = []  # Record cumulative costs
        self.cost_by_question_type = {}  # Track costs by question type
        self.total_question_count = 0  # Total number of questions


        # VaGeRy instance (only initialised when --vagery is set)
        self.vagery = None
        if self.vagery_active:
            self.vagery = VaGeRy(num_class=self.K, device=str(self.device))

        # Added: track CQS (Consecutive Queries per Sample)
        self.cqs_history = []          # Average CQS for each round
        self.cqs_log_file = os.path.join(self.log_dir, self.tag + '_cqs.csv')
        with open(self.cqs_log_file, 'w') as f:
            f.write('round,avg_cqs,n_streaks,streaks\n')

        # Create the cost log file
        self.cost_log_file = os.path.join(self.log_dir, self.tag + '_costs.csv')
        with open(self.cost_log_file, 'w') as f:
            f.write('round,total_cost,actual_cost,question_count,cost_per_question,cumulative_cost\n')

        self.val_log_file = os.path.join(self.log_dir, self.tag + '_validation.csv')
        with open(self.val_log_file, 'w') as f:
            f.write('timestamp,round_num,epoch,val_loss,val_acc1,val_acc5\n')

        # Question-type cost statistics file
        self.question_cost_file = os.path.join(self.log_dir, self.tag + '_question_costs.csv')
        with open(self.question_cost_file, 'w') as f:
            f.write('round,question_type,question_index,cost,answer\n')

        # Pre-labeling
        self.prelabel_ratio = args.prelabel_ratio

        if self.prelabel_ratio > 0:
            indices = np.random.permutation(self.N)
            prelabel_num = int(self.N * self.prelabel_ratio)
            prelabel_inds = indices[:prelabel_num]
            for i in prelabel_inds:
                self.train_annotation[i] = False
                self.train_annotation[i][self.train_label[i]] = True
                self.train_annotation_sum[i] = 1

            self.logger.info('Pre-labeling examples %d %d ... %d %d' % (
                prelabel_inds[0], prelabel_inds[1], prelabel_inds[-2], prelabel_inds[-1]))

            # Create a subset of the pre-labeled dataset
            self.optimization_dataset = Subset(self.train_loader.dataset, prelabel_inds)
            self.optimization_loader = DataLoader(
                self.optimization_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers
            )

            self.logger.info(
                'Adding %d prelabeled examples into optimization pool' % prelabel_num)

    def reinitialize(self):
        reinit_network(self.net, self.args)

    def get_annotation_tensor(self, indices):
        """Get annotation tensors for the specified indices"""
        annotation = torch.from_numpy(self.train_annotation[indices]).float().to(self.device)
        return annotation


    def _load_clip_entropy(self, entropy_path):
        """Load fixed, offline-computed CLIP entropy for CIFAR-100 train samples."""
        if not os.path.isfile(entropy_path):
            raise FileNotFoundError(
                f'CLIP entropy file not found: {entropy_path}. '
                'Run the offline CLIP entropy preprocessing script first, '
                'or set use_clip_entropy=False.'
            )

        loaded = np.load(entropy_path, allow_pickle=False)
        stored_labels = None
        try:
            if isinstance(loaded, np.lib.npyio.NpzFile):
                entropy_key = next(
                    (key for key in ('entropy', 'clip_entropy', 'entropies')
                     if key in loaded.files),
                    None
                )
                if entropy_key is None:
                    raise KeyError(
                        f'No entropy array found in {entropy_path}. '
                        f'Available keys: {loaded.files}'
                    )
                entropy = np.asarray(loaded[entropy_key], dtype=np.float64).reshape(-1)
                if 'fine_labels' in loaded.files:
                    stored_labels = np.asarray(loaded['fine_labels']).reshape(-1)
            else:
                entropy = np.asarray(loaded, dtype=np.float64).reshape(-1)
        finally:
            if isinstance(loaded, np.lib.npyio.NpzFile):
                loaded.close()

        if len(entropy) != self.N:
            raise ValueError(
                f'CLIP entropy length ({len(entropy)}) does not match '
                f'CIFAR-100 training set size ({self.N}). '
                'Check that entropy was computed for the train split and '
                'saved in the original dataset index order.'
            )

        if not np.all(np.isfinite(entropy)):
            raise ValueError('CLIP entropy contains NaN or Inf values.')
        if np.any(entropy < 0):
            raise ValueError('CLIP entropy must be non-negative.')

        # If the preprocessing file stores labels, use them only to verify
        # sample-index alignment; labels are not used to compute entropy.
        if stored_labels is not None:
            if len(stored_labels) != self.N:
                raise ValueError(
                    f'fine_labels length ({len(stored_labels)}) does not match '
                    f'training set size ({self.N}).'
                )
            if not np.array_equal(stored_labels.astype(int), self.train_label.astype(int)):
                raise ValueError(
                    'The fine_labels stored with CLIP entropy do not match '
                    'the current CIFAR-100 train-loader index order.'
                )

        return entropy.astype(np.float64, copy=False)

    def _get_sample_question_costs(self, sample_idx):
        """Return all question costs for one sample, optionally adding fixed CLIP entropy."""
        sample_costs = np.asarray(self.costs, dtype=np.float64)
        if self.use_clip_entropy:
            sample_costs = sample_costs + float(self.clip_entropy[int(sample_idx)])
        return sample_costs

    def _get_pair_cost(self, sample_idx, question_idx):
        """Return the actual cost of one (sample, question) pair."""
        cost = float(self.costs[int(question_idx)])
        if self.use_clip_entropy:
            cost += float(self.clip_entropy[int(sample_idx)])
        return cost

    def _get_pair_costs(self, sample_indices, question_indices):
        """Vectorized costs for aligned sample-index/question-index arrays."""
        sample_indices = np.asarray(sample_indices, dtype=int)
        question_indices = np.asarray(question_indices, dtype=int)
        pair_costs = np.asarray(self.costs[question_indices], dtype=np.float64)
        if self.use_clip_entropy:
            pair_costs = pair_costs + self.clip_entropy[sample_indices]
        return pair_costs

    def _get_cost_matrix(self, sample_indices=None):
        """Return a (number of samples, number of questions) pair-cost matrix."""
        if sample_indices is None:
            sample_indices = np.arange(self.N, dtype=int)
        sample_indices = np.asarray(sample_indices, dtype=int)

        if self.use_clip_entropy:
            return (
                np.asarray(self.costs, dtype=np.float64)[None, :]
                + self.clip_entropy[sample_indices, None]
            )

        # Broadcast the original question-only costs without changing them.
        return np.broadcast_to(
            np.asarray(self.costs, dtype=np.float64)[None, :],
            (len(sample_indices), len(self.costs))
        )

    def log(self, trainval, oepoch, loss, acc1=None, acc5=None):
        """Record log information"""
        msg = ['Query count=[%d]' % self.total_cost]
        if oepoch is not None:
            msg.append('Optimization epoch=[%d]' % oepoch)
        msg.append('full=[%f]' % (self.train_annotation_sum == 1).mean())
        msg.append('avg=[%f]' % self.train_annotation_sum.mean())
        if loss is not None:
            msg.append('%s-loss=[%f]' % (trainval, loss))
        if acc1 is not None:
            msg.append('%s-acc-top1=[%f]' % (trainval, acc1))
        if acc5 is not None:
            msg.append('%s-acc-top5=[%f]' % (trainval, acc5))
        self.logger.info(' '.join(msg))

    def record_annotation(self, index, question, old_annotation, new_annotation, prior):
        """Record annotations"""
        lines = ['%d %d %s %s\n' % (
            i, qj, ' '.join(['%d' % x for x in np.logical_xor(oa, na)]), ' '.join(['%f' % x for x in pr]))
                 for (i, qj, oa, na, pr) in zip(index, question, old_annotation, new_annotation, prior)]
        with open(self.book_file, 'a') as book:
            book.write(''.join(lines))


    def compute_sample_entropy(self, train_prior, indices=None):
        """Compute atomic-class entropy for the specified samples"""
        epsilon = 1e-8

        if indices is None:
            N = len(train_prior)
            sample_entropy = np.zeros(N)

            for i in range(N):
                if self.train_annotation_sum[i] == 1:
                    # Already fully labeled; entropy is zero
                    sample_entropy[i] = 0.0
                else:
                    # Compute the entropy of the current sample's predicted distribution over atomic classes
                    probs = train_prior[i]

                    # Filter out classes with zero probability to avoid log(0)
                    mask = probs > epsilon
                    if np.any(mask):
                        valid_probs = probs[mask]
                        # Compute entropy: H = -∑ p * log(p)
                        entropy = -np.sum(valid_probs * np.log2(valid_probs + epsilon))
                        sample_entropy[i] = entropy
                    else:
                        sample_entropy[i] = 0.0
            return sample_entropy
        else:
            sample_entropy = np.zeros(len(indices))

            for idx, i in enumerate(indices):
                if self.train_annotation_sum[i] == 1:
                    sample_entropy[idx] = 0.0
                else:
                    probs = train_prior[i]
                    mask = probs > epsilon
                    if np.any(mask):
                        valid_probs = probs[mask]
                        entropy = -np.sum(valid_probs * np.log2(valid_probs + epsilon))
                        sample_entropy[idx] = entropy
                    else:
                        sample_entropy[idx] = 0.0
            return sample_entropy

    def _halc_binary_entropy(self, p):
        """HALC-style uncertainty for a sample-query pair.

        In the original HALC paper, uncertainty is defined by the distance to the
        decision boundary of an instance-label classifier. In this codebase, a
        query q is a binary mask over atomic classes, so we use the binary entropy
        of the model-estimated Yes/No posterior as the uncertainty of (x, q).
        """
        eps = self.eps if hasattr(self, 'eps') else 1e-8
        p = np.clip(p, eps, 1.0 - eps)
        return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

    def compute_halc_score(self, train_prior, indices=None, use_cost=True):
        """Compute HALC-style score for sample-query pairs.

        This is an adaptation of HALC to the current partial-feedback setting:
        - original instance-label pair (x_i, y_j) -> sample-query pair (x_i, q_j);
        - relevance of y_j -> Yes/No answer probability of q_j;
        - ancestor/descendant label contribution -> inferred from query-mask inclusion;
        - cost-effective selection is performed by a HALC/POSS-style batch selector, not by directly dividing informativeness by cost.

        The implementation follows the final non-redundant HALC definition:
            I_ij = 1[h_ij=1] * U_anc + 1[h_ij=-1] * U_des + U_ij,
        with U_anc = U_ij and U_des approximated by the sum of leaf-query
        uncertainties covered by the query subtree.
        """
        Q = self.Q.astype(bool)
        Q_float = self.Q.astype(float)

        if indices is None:
            idx_array = np.arange(self.N)
            pr = train_prior
            anno = self.train_annotation.astype(bool)
            anno_sum = self.train_annotation_sum
        else:
            idx_array = np.asarray(indices, dtype=int)
            pr = train_prior[idx_array]
            anno = self.train_annotation[idx_array].astype(bool)
            anno_sum = self.train_annotation_sum[idx_array]

        # p_yes for each sample-query pair under the current masked posterior.
        p_yes = np.dot(pr, Q_float.T)
        U = self._halc_binary_entropy(p_yes)

        # Estimate relevance h_ij. To avoid changing the pipeline and using extra
        # features, we use the current posterior decision p_yes >= 0.5 as a
        # lightweight substitute for HALC's kNN majority voting relevance estimate.
        h_pos = (p_yes >= 0.5)

        # Ancestor contribution follows the non-redundant HALC definition.
        U_anc = U

        # Descendant contribution: sum uncertainties of leaf/atomic queries inside
        # the subtree represented by q. In this codebase, the first K rows are
        # identity atomic queries, but we infer them robustly by row-sum == 1.
        leaf_query_indices = np.where(Q.sum(axis=1) == 1)[0]
        U_leaf_by_class = np.zeros((len(idx_array), self.K), dtype=float)
        for q_leaf in leaf_query_indices:
            cls = int(np.argmax(Q[q_leaf]))
            U_leaf_by_class[:, cls] = np.maximum(U_leaf_by_class[:, cls], U[:, q_leaf])
        U_des = np.dot(U_leaf_by_class, Q_float.T)

        informativeness = np.where(h_pos, U_anc, U_des) + U

        # Feasible query: the current candidate set must contain both Yes-side and
        # No-side classes; otherwise the query cannot refine S_i.
        n_yes_candidates = np.dot(anno.astype(float), Q_float.T)
        n_no_candidates = np.dot(anno.astype(float), (1.0 - Q_float).T)
        valid = (anno_sum[:, None] > 1) & (n_yes_candidates > 0) & (n_no_candidates > 0)

        # Do not ask the same query for the same sample repeatedly.
        for local_pos, global_i in enumerate(idx_array):
            if self.asked_per_sample[global_i]:
                valid[local_pos, list(self.asked_per_sample[global_i])] = False

        # Return raw HALC-style informativeness.  For the cost-aware HALC
        # baseline, the batch is selected by the POSS-style subset selector
        # below, following the original HALC paper.  We intentionally do not
        # use the simple ratio informativeness / cost here.
        score = informativeness.copy()
        score[~valid] = 0.0
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        return score

    def _halc_poss_select_batch(self, informativeness, budget, candidate_cap=None, max_iter=None):
        """Select a cost-effective batch using a HALC/POSS-style subset selector.

        The original HALC method formulates batch selection as a bi-objective
        problem: maximize total hierarchical informativeness and minimize total
        annotation cost.  Here we keep that idea in the current sample-query
        setting.  Each candidate element is a feasible pair (sample, query),
        whose value is the HALC-style informativeness and whose cost is the
        corresponding query cost.

        To keep the implementation scalable for CIFAR/TinyImageNet query pools,
        we first keep the most informative feasible pairs as the POSS candidate
        universe, then run a Pareto-based randomized subset search.  This is not
        a simple informativeness/cost ratio ranking.
        """
        eps = self.eps if hasattr(self, 'eps') else 1e-8
        budget = float(budget)
        if budget <= 0:
            return []

        rows, cols = np.where(informativeness > eps)
        if len(rows) == 0:
            return []

        values = informativeness[rows, cols].astype(float)
        costs = self._get_pair_costs(rows, cols).astype(float)
        affordable = costs <= budget
        rows, cols, values, costs = rows[affordable], cols[affordable], values[affordable], costs[affordable]
        if len(rows) == 0:
            return []

        if candidate_cap is None:
            candidate_cap = int(getattr(self.args, 'halc_candidate_cap', 5000))
        candidate_cap = max(1, min(candidate_cap, len(rows)))

        # HALC/POSS optimizes informativeness and cost jointly.  The pruning here
        # only restricts the search universe for efficiency; it does not rank by
        # value/cost.
        if len(rows) > candidate_cap:
            keep = np.argpartition(-values, candidate_cap - 1)[:candidate_cap]
            rows, cols, values, costs = rows[keep], cols[keep], values[keep], costs[keep]

        n = len(rows)
        if max_iter is None:
            max_iter = int(getattr(self.args, 'halc_poss_iter', min(50000, max(2000, 10 * n))))

        # A sparse solution is represented by a frozenset of candidate indices.
        # Store (selected_set, total_info, total_cost).
        population = [(frozenset(), 0.0, 0.0)]

        def dominates(sol_a, sol_b):
            # Maximize information and minimize cost.
            _, info_a, cost_a = sol_a
            _, info_b, cost_b = sol_b
            return (info_a >= info_b and cost_a <= cost_b and
                    (info_a > info_b or cost_a < cost_b))

        for _ in range(max_iter):
            parent_set, parent_info, parent_cost = random.choice(population)
            child = set(parent_set)
            child_info = parent_info
            child_cost = parent_cost

            # POSS flips each bit with probability 1/n.  The following sparse
            # implementation has the same expected number of flips but avoids
            # materializing a dense binary vector.
            num_flips = max(1, np.random.poisson(1.0))
            flip_ids = np.random.randint(0, n, size=num_flips)
            for fid in flip_ids:
                if fid in child:
                    child.remove(fid)
                    child_info -= values[fid]
                    child_cost -= costs[fid]
                else:
                    child.add(fid)
                    child_info += values[fid]
                    child_cost += costs[fid]

            # Match HALC's relaxed objective: empty solutions and overly expensive
            # solutions are not useful.  We still allow cost up to 2*budget during
            # search, as in the original bi-objective formulation.
            if len(child) == 0 or child_cost >= 2.0 * budget:
                continue

            child_sol = (frozenset(child), float(child_info), float(child_cost))
            if any(dominates(sol, child_sol) for sol in population):
                continue

            population = [sol for sol in population if not dominates(child_sol, sol)]
            population.append(child_sol)

        feasible = [sol for sol in population if 0 < sol[2] <= budget]
        if not feasible:
            # Fallback: choose the single most informative affordable pair.
            best = int(np.argmax(values))
            return [(int(rows[best]), int(cols[best]))]

        best_set, best_info, best_cost = max(feasible, key=lambda sol: sol[1])
        selected = [(int(rows[k]), int(cols[k])) for k in best_set]
        selected.sort(key=lambda pair: -informativeness[pair[0], pair[1]])
        return selected

    def _apply_halc_selected_batch(self, selected_pairs, round_num, train_prior, round_set, total_current_money):
        """Query a HALC-selected batch and update candidate label sets.

        This reuses the same oracle simulation, annotation recording, cost
        recording, and candidate-set update logic as the existing partial-feedback
        branch, so the only changed part is the HALC batch selection mechanism.
        """
        round_cost = 0
        round_actual_cost = 0.0
        round_question_count = 0
        stop_after_round = False
        stop_entire_run = False

        for idx, qidx in selected_pairs:
            if self.train_annotation_sum[idx] == 1:
                continue
            if qidx in self.asked_per_sample[idx] or (idx, qidx) in self.asked_pairs:
                continue

            q_bool = self.Q[qidx].astype(bool)
            old_anno = self.train_annotation[idx].copy()
            has_positive = np.any(old_anno & q_bool)
            has_negative = np.any(old_anno & (~q_bool))
            if not (has_positive and has_negative):
                continue

            question_cost = self._get_pair_cost(idx, qidx)
            if round_actual_cost + question_cost > self.round_budget_cost:
                stop_after_round = True
                break
            if total_current_money + question_cost > self.total_money:
                stop_after_round = True
                stop_entire_run = True
                break

            answer = self.Q[qidx, self.train_label[idx]]
            self._cqs_record_query(idx)

            round_actual_cost += question_cost
            total_current_money += question_cost
            round_question_count += 1
            round_cost += 1
            self.record_question_cost(round_num, 'partial_halc', qidx, question_cost, answer)

            self.asked_pairs.add((idx, qidx))
            self.asked_per_sample[idx].add(qidx)

            if answer == 1:
                new_anno = old_anno & q_bool
            else:
                new_anno = old_anno & (~q_bool)

            self.train_annotation[idx] = new_anno
            self.train_annotation_sum[idx] = new_anno.sum()

            self.record_annotation([idx], [qidx], [old_anno], [new_anno], [train_prior[idx]])
            round_set.add(idx)

            # Keep the posterior consistent for the remaining bookkeeping of this
            # round.  The model itself is updated later by optimize().
            new_prior = train_prior[idx] * new_anno
            if new_prior.sum() > 0:
                new_prior = new_prior / new_prior.sum()
                train_prior[idx] = new_prior
                self.train_prior[idx] = new_prior

        return (round_cost, round_actual_cost, round_question_count,
                total_current_money, round_set, stop_after_round, stop_entire_run)


    def compute_gradnorm(self, loss):
        """Compute the gradient norm"""
        grad_norm = torch.tensor([]).to(self.device)

        self.net.zero_grad()
        loss.backward(retain_graph=True)
        for param in self.net.parameters():
            if param.grad is not None:
                gradnorm = torch.norm(param.grad)
                gradnorm = gradnorm.unsqueeze(0)
                grad_norm = torch.cat((grad_norm, gradnorm), 0)

        return grad_norm

    def get_uncertainty_ent_gradnorm(self, unlabeled_loader):
        """Compute uncertainty using the ent-gradnorm strategy"""
        print(len(unlabeled_loader))
        print(unlabeled_loader.batch_size)

        self.net.eval()
        uncertainty = torch.tensor([]).to(self.device)

        for j in range(1):  # Run only once
            for (inputs, labels, indices) in unlabeled_loader:
                inputs = inputs.to(self.device)

                scores = self.net(inputs)
                posterior = F.softmax(scores, dim=1)

                loss = Categorical(probs=posterior).entropy().mean()

                pred_gradnorm = self.compute_gradnorm(loss)
                pred_gradnorm = torch.sum(pred_gradnorm)
                pred_gradnorm = pred_gradnorm.unsqueeze(0)

                uncertainty = torch.cat((uncertainty, pred_gradnorm), 0)
        print("uncertainty.size()",uncertainty.size())

        return uncertainty.cpu()

    def get_uncertainty_learning_loss(self, unlabeled_loader):
        """Compute uncertainty using the LearningLoss strategy"""
        self.net.eval()
        uncertainty = torch.tensor([]).to(self.device)

        with torch.no_grad():
            for (inputs, labels, indices) in unlabeled_loader:
                inputs = inputs.cuda()

                scores, _, _, features = self.net(inputs)
                pred_loss = self.net(features)
                pred_loss = pred_loss.view(pred_loss.size(0))

                uncertainty = torch.cat((uncertainty, pred_loss), 0)

        return uncertainty.cpu()


    def _extract_features_and_probs(self, loader):
        """Extract penultimate features and softmax probabilities."""
        self.net.eval()
        feats_list, probs_list = [], []
        with torch.no_grad():
            for inputs, _, _ in loader:
                inputs = inputs.to(self.device)
                output = self.net(inputs)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
                probs = torch.softmax(logits, dim=1)
                feats_list.append(probs.cpu())
                probs_list.append(probs.cpu())
        return torch.cat(feats_list), torch.cat(probs_list)

    def get_uncertainty_gpal(self, unlabeled_loader, labeled_loader, current_acc):
        """GPAL GP-surrogate uncertainty scoring.

        Returns scores (higher = more informative) for the unlabeled pool.
        The caller sorts descending and selects the top-k.
        """
        lab_feats, lab_probs = self._extract_features_and_probs(labeled_loader)
        unlab_feats, unlab_probs = self._extract_features_and_probs(unlabeled_loader)

        N = len(unlab_feats)
        n_select = min(N, 100)
        if N == 0:
            return torch.tensor([])

        gp = GPSurrogate(n_classes=self.K, n_basis=min(500, N))
        selected_rel = gp.fit_and_select(
            lab_feats, lab_probs, unlab_feats, unlab_probs,
            n_select=n_select, current_acc=current_acc)

        scores = np.zeros(N)
        scores[selected_rel] = 1.0
        return torch.from_numpy(scores)

    def get_uncertainty_joda(self, unlabeled_loader):
        """Joda coverage-based uncertainty scoring.

        Higher scores = lower coverage = more uncertain.
        Updates self.SA_cache for future rounds.
        """
        self.net.eval()
        scores_list = []
        with torch.no_grad():
            for inputs, _, _ in unlabeled_loader:
                inputs = inputs.to(self.device)
                output = self.net(inputs)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
                probs = torch.softmax(logits, dim=1)
                feats = inputs.flatten(1)

                for i in range(inputs.size(0)):
                    feat = feats[i].cpu().numpy()
                    prob = probs[i].cpu().numpy()
                    label = int(np.argmax(prob))

                    if label in self.SA_cache and len(self.SA_cache[label]) > 0:
                        sa_arr = np.array(self.SA_cache[label])
                        dist_a = np.min(np.linalg.norm(feat - sa_arr, axis=1))
                    else:
                        dist_a = np.inf

                    dist_b = np.inf
                    for k, v in self.SA_cache.items():
                        if k != label and len(v) > 0:
                            d = np.min(np.linalg.norm(feat - np.array(v), axis=1))
                            if d < dist_b:
                                dist_b = d

                    dsa = dist_a / dist_b if dist_b > 0 else 1e-6
                    w0, w1 = self.joda_weight
                    s0, s1 = self.joda_std
                    score = min(w0, 1.0) * ((prob[label] - w1) / s1) + \
                        max(1.0 - w0, 0.0) * ((dsa - w0) / s1)
                    scores_list.append(score)

        if scores_list:
            return torch.tensor(scores_list)
        return torch.tensor([])

    def get_uncertainty_vagery(self, unlabeled_loader):
        """VaGeRy rectified entropy: memory_step then return rectified entropy."""
        self.vagery.memory_step(self.net, unlabeled_loader)
        return self.vagery.get_rectified_entropy(self.net, unlabeled_loader)

    def _update_sa_cache(self, labeled_loader):
        """Update SA cache for Joda with currently labeled pool features."""
        self.net.eval()
        with torch.no_grad():
            for inputs, labels, _ in labeled_loader:
                inputs = inputs.to(self.device)
                output = self.net(inputs)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
                feats = inputs.flatten(1).cpu().numpy()
                preds = torch.softmax(logits, dim=1).argmax(1).cpu().numpy()
                for i in range(len(feats)):
                    lbl = int(preds[i])
                    if lbl not in self.SA_cache:
                        self.SA_cache[lbl] = []
                    self.SA_cache[lbl].append(feats[i])

    def _refine_minmax_normalize(self, values):
        """Min-max normalize a 1D numpy array for REFINE-style scoring."""
        values = np.asarray(values, dtype=float)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if values.size == 0:
            return values
        v_min, v_max = np.min(values), np.max(values)
        if v_max - v_min < 1e-12:
            return np.ones_like(values)
        return (values - v_min) / (v_max - v_min + 1e-12)

    def _refine_sample_scores(self, train_prior, pool_indices, strategy):
        """Compute sample-level scores used by REFINE progressive filtering.

        REFINE-EIG only uses these scores to rank/filter samples.  Question
        selection is still handled by the original full-feedback EIG logic.
        Supported lightweight strategies: random, least_confident, entropy,
        and margin.
        """
        pool_indices = np.asarray(pool_indices, dtype=int)
        if len(pool_indices) == 0:
            return np.array([], dtype=float)

        strategy = strategy.lower()
        pr = train_prior[pool_indices]
        pr = np.nan_to_num(pr, nan=0.0, posinf=0.0, neginf=0.0)

        if strategy == 'random':
            return np.random.rand(len(pool_indices))

        if strategy in ['least_confident', 'lc']:
            return 1.0 - np.max(pr, axis=1)

        if strategy == 'entropy':
            eps = self.eps if hasattr(self, 'eps') else 1e-8
            return -np.sum(pr * np.log2(pr + eps), axis=1)

        if strategy in ['margin', 'ms']:
            if pr.shape[1] < 2:
                return np.zeros(len(pool_indices), dtype=float)
            top2 = np.partition(pr, -2, axis=1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]
            return 1.0 - margin

        raise ValueError(f'Unknown REFINE filtering strategy: {strategy}')

    def _refine_select_by_strategy(self, pool_indices, train_prior, strategy, select_size):
        """Select top samples from a given pool using one lightweight strategy."""
        pool_indices = np.asarray(pool_indices, dtype=int)
        if len(pool_indices) == 0:
            return np.array([], dtype=int)

        select_size = int(min(max(1, select_size), len(pool_indices)))
        if strategy.lower() == 'random':
            return np.random.choice(pool_indices, size=select_size, replace=False)

        scores = self._refine_sample_scores(train_prior, pool_indices, strategy)
        if len(scores) <= select_size:
            order = np.argsort(-scores)
            return pool_indices[order]

        top_pos = np.argpartition(-scores, select_size - 1)[:select_size]
        top_pos = top_pos[np.argsort(-scores[top_pos])]
        return pool_indices[top_pos]

    def _refine_progressive_filtering(self, scope, train_prior):
        """REFINE-style progressive filtering over sample indices.

        The implementation follows the REFINE idea: multiple sample-level
        strategies repeatedly filter the current candidate pool and the union of
        their selected samples forms the next pool.  To keep the baseline light,
        the default strategy set is Random + LC + Entropy + Margin.
        """
        scope = np.asarray(scope, dtype=int)
        if len(scope) == 0:
            return scope

        if self.dataset == 'cifar10':
            default_max_pool = 2500
            default_min_pool = 1000
            default_filter_b = 250
        elif self.dataset == 'cifar100':
            default_max_pool = 4000
            default_min_pool = 2000
            default_filter_b = 500
        elif self.dataset in ('tinyimagenet200', 'imagenet64_100'):
            default_max_pool = 8000
            default_min_pool = 4000
            default_filter_b = 1000
        else:
            default_max_pool = 3000
            default_min_pool = 1000
            default_filter_b = 300

        R = int(getattr(self.args, 'refine_filter_rounds', 5))
        J = int(getattr(self.args, 'refine_filter_repeats', 10))
        alpha = float(getattr(self.args, 'refine_filter_alpha', 0.4))

        max_pool = int(getattr(self.args, 'refine_max_pool', default_max_pool))
        min_pool = int(getattr(self.args, 'refine_min_pool', default_min_pool))
        filter_b = int(getattr(self.args, 'refine_filter_b', default_filter_b))

        max_pool = max(1, min(max_pool, len(scope)))
        min_pool = max(1, min(min_pool, max_pool, len(scope)))
        filter_b = max(1, min(filter_b, len(scope)))
        strategies = getattr(self.args, 'refine_strategies', None)
        if strategies is None:
            strategies = ['random', 'least_confident', 'entropy', 'margin']
        elif isinstance(strategies, str):
            strategies = [s.strip() for s in strategies.split(',') if s.strip()]

        current_pool = scope.copy()
        vote_count = np.zeros(self.N, dtype=float)

        for r in range(max(1, R)):
            next_set = set()
            if len(current_pool) == 0:
                break

            for strategy in strategies:
                for _ in range(max(1, J)):
                    sub_size = int(np.ceil(alpha * len(current_pool)))
                    sub_size = max(1, min(len(current_pool), max(filter_b, sub_size)))
                    sub_pool = np.random.choice(current_pool, size=sub_size, replace=False)
                    chosen = self._refine_select_by_strategy(
                        sub_pool, train_prior, strategy, min(filter_b, len(sub_pool))
                    )
                    if len(chosen) > 0:
                        next_set.update(int(x) for x in chosen)
                        vote_count[chosen] += 1.0

            if len(next_set) == 0:
                break

            current_pool = np.array(sorted(next_set), dtype=int)

            # Keep the filtered pool computationally manageable for UHerding.
            if len(current_pool) > max_pool:
                uncertainty = self._refine_sample_scores(train_prior, current_pool, 'margin')
                order = np.lexsort((-uncertainty, -vote_count[current_pool]))
                current_pool = current_pool[order[:max_pool]]

            self.logger.info(
                'REFINE-EIG filtering round %d/%d: pool size=%d',
                r + 1, R, len(current_pool)
            )

        if len(current_pool) == 0:
            current_pool = scope.copy()

        # Avoid an overly small refined pool; fill with high-margin samples from
        # the original scope if necessary.
        if len(current_pool) < min_pool and len(scope) > len(current_pool):
            current_set = set(int(x) for x in current_pool)
            remaining = np.array([x for x in scope if int(x) not in current_set], dtype=int)
            if len(remaining) > 0:
                rem_scores = self._refine_sample_scores(train_prior, remaining, 'margin')
                add_count = min(len(remaining), min_pool - len(current_pool))
                add_pos = np.argsort(-rem_scores)[:add_count]
                current_pool = np.concatenate([current_pool, remaining[add_pos]])

        return current_pool.astype(int)

    def _refine_extract_features_for_indices(self, indices, train_prior=None):
        """Extract sample features for REFINE UHerding-style ranking.

        If the network does not expose intermediate features, the function falls
        back to softmax probabilities, which keeps REFINE-EIG compatible with the
        existing model interfaces.
        """
        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            return np.empty((0, self.K), dtype=np.float32)

        dataset = Subset(self.train_loader.dataset, indices.tolist())
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers
        )

        self.net.eval()
        feats_list = []
        try:
            with torch.no_grad():
                for inputs, _, _ in loader:
                    inputs = inputs.to(self.device)
                    output = self.net(inputs)
                    if isinstance(output, (tuple, list)):
                        logits = output[0]
                        feat_obj = output[-1]
                    else:
                        logits = output
                        feat_obj = None

                    if feat_obj is None:
                        feat = torch.softmax(logits, dim=1)
                    else:
                        if isinstance(feat_obj, (tuple, list)):
                            feat = feat_obj[-1]
                        else:
                            feat = feat_obj
                        if not torch.is_tensor(feat) or feat.size(0) != inputs.size(0):
                            feat = torch.softmax(logits, dim=1)
                        elif feat.dim() == 4:
                            feat = F.adaptive_avg_pool2d(feat, (1, 1)).view(feat.size(0), -1)
                        elif feat.dim() > 2:
                            feat = feat.view(feat.size(0), -1)
                    feats_list.append(feat.detach().cpu().float().numpy())
            if feats_list:
                return np.concatenate(feats_list, axis=0)
        except Exception as exc:
            self.logger.warning('REFINE-EIG feature extraction failed, fallback to train_prior: %s', exc)

        if train_prior is not None:
            return train_prior[indices].astype(np.float32)
        return np.eye(self.K, dtype=np.float32)[self.train_label[indices]]

    def _refine_uherding_rank(self, refined_pool, train_prior):
        """Rank refined samples with UHerding-style uncertainty-weighted coverage.

        The selected order is used as the sample ranking.  It does not directly
        update annotations; the original full-feedback question-selection loop
        still asks EIG questions for each ranked sample.
        """
        refined_pool = np.asarray(refined_pool, dtype=int)
        if len(refined_pool) == 0:
            return refined_pool

        if self.dataset in ['cifar10', 'cifar100']:
            default_labeled_cap = 2500
        elif self.dataset in ('tinyimagenet200', 'imagenet64_100', 'imagenet64'):
            default_labeled_cap = 5000
        else:
            default_labeled_cap = 3000

        rank_size = int(getattr(self.args, 'refine_rank_size', len(refined_pool)))
        rank_size = max(1, min(rank_size, len(refined_pool)))
        labeled_cap = int(getattr(self.args, 'refine_labeled_cap', default_labeled_cap))

        u_features = self._refine_extract_features_for_indices(refined_pool, train_prior=train_prior)
        if u_features.ndim != 2 or len(u_features) != len(refined_pool):
            u_features = train_prior[refined_pool].astype(np.float32)

        labeled_indices = np.where(self.train_annotation_sum == 1)[0]
        if len(labeled_indices) > labeled_cap:
            labeled_indices = np.random.choice(labeled_indices, size=labeled_cap, replace=False)

        if len(labeled_indices) > 0:
            l_features = self._refine_extract_features_for_indices(labeled_indices, train_prior=train_prior)
        else:
            l_features = np.empty((0, u_features.shape[1]), dtype=np.float32)

        # L2 normalization, following the uploaded UHerding implementation.
        def _normalize(x):
            x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            return x / (norm + 1e-12)

        u_features = _normalize(u_features)
        if len(l_features) > 0 and l_features.shape[1] == u_features.shape[1]:
            l_features = _normalize(l_features)
        else:
            l_features = np.empty((0, u_features.shape[1]), dtype=np.float32)

        gamma = getattr(self.args, 'refine_gamma', None)
        if gamma is None:
            sample_count = min(len(u_features), 1000)
            sample_ids = np.random.choice(len(u_features), size=sample_count, replace=False)
            sample_dist = pairwise_distances(u_features[sample_ids], u_features[sample_ids], metric='euclidean')
            nonzero = sample_dist[sample_dist > 1e-12]
            median_sq = np.median(nonzero ** 2) if nonzero.size > 0 else 1.0
            gamma = 1.0 / (median_sq + 1e-12)
        gamma = float(gamma)

        dist_uu = pairwise_distances(u_features, u_features, metric='euclidean')
        K = np.exp(-gamma * (dist_uu ** 2))

        if len(l_features) > 0:
            dist_ul = pairwise_distances(u_features, l_features, metric='euclidean')
            K_l = np.exp(-gamma * (dist_ul ** 2))
            max_kernels = K_l.max(axis=1)
        else:
            max_kernels = np.zeros(len(refined_pool), dtype=float)

        uncertainty = self._refine_sample_scores(train_prior, refined_pool, 'margin')
        uncertainty = self._refine_minmax_normalize(uncertainty)

        selected_local = []
        selected_scores = []
        available = np.ones(len(refined_pool), dtype=bool)

        for _ in range(rank_size):
            gains = np.mean(uncertainty[:, None] * np.maximum(K - max_kernels[:, None], 0.0), axis=0)
            gains[~available] = -np.inf
            best_local = int(np.argmax(gains))
            if not np.isfinite(gains[best_local]):
                break
            selected_local.append(best_local)
            selected_scores.append(float(gains[best_local]))
            available[best_local] = False
            max_kernels = np.maximum(max_kernels, K[:, best_local])

        ranked = refined_pool[selected_local]
        self.logger.info(
            'REFINE-EIG UHerding ranked %d/%d refined samples',
            len(ranked), len(refined_pool)
        )
        return ranked.astype(int)

    def _refine_rank_samples(self, scope, train_prior):
        """Return an argsort array for full-feedback sample ordering.

        The returned values are positions within `scope`, so the caller can keep
        using the original line `scope = scope[argsort]` without changing the
        downstream full-feedback question-selection code.
        """
        scope = np.asarray(scope, dtype=int)
        if len(scope) == 0:
            return np.array([], dtype=int)

        refined_pool = self._refine_progressive_filtering(scope, train_prior)
        ranked_refined = self._refine_uherding_rank(refined_pool, train_prior)

        ranked_set = set(int(x) for x in ranked_refined)
        remaining = np.array([x for x in scope if int(x) not in ranked_set], dtype=int)
        if len(remaining) > 0:
            rem_scores = self._refine_sample_scores(train_prior, remaining, 'margin')
            remaining = remaining[np.argsort(-rem_scores)]

        ordered_global = np.concatenate([ranked_refined, remaining]) if len(ranked_refined) > 0 else remaining
        pos = {int(idx): p for p, idx in enumerate(scope)}
        argsort = np.array([pos[int(idx)] for idx in ordered_global if int(idx) in pos], dtype=int)

        self.logger.info(
            'REFINE-EIG generated sample ranking: scope=%d, refined=%d, ranked=%d',
            len(scope), len(refined_pool), len(ranked_refined)
        )
        return argsort

    def _cqs_reset_round(self):
        """Reset CQS tracking for the current round"""
        self._cqs_current_sample = None
        self._cqs_current_streak = 0
        self._cqs_round_streaks = []

    def _cqs_record_query(self, sample_idx):
        """Record one query for sample_idx and handle streak transitions automatically"""
        if sample_idx == self._cqs_current_sample:
            self._cqs_current_streak += 1
        else:
            if self._cqs_current_sample is not None and self._cqs_current_streak > 0:
                self._cqs_round_streaks.append(self._cqs_current_streak)
            self._cqs_current_sample = sample_idx
            self._cqs_current_streak = 1

    def _cqs_finalize_round(self, round_num):
        """End the current round and record CQS"""
        if self._cqs_current_sample is not None and self._cqs_current_streak > 0:
            self._cqs_round_streaks.append(self._cqs_current_streak)
        avg_cqs = np.mean(self._cqs_round_streaks) if self._cqs_round_streaks else 0.0
        self.cqs_history.append(avg_cqs)
        streaks_str = '|'.join(str(s) for s in self._cqs_round_streaks)
        with open(self.cqs_log_file, 'a') as f:
            f.write(f'{round_num},{avg_cqs:.4f},{len(self._cqs_round_streaks)},{streaks_str}\n')
        self.logger.info(f'CQS Round {round_num}: avg={avg_cqs:.2f}, n_streaks={len(self._cqs_round_streaks)}, '
                         f'streaks={self._cqs_round_streaks[:20]}{"..." if len(self._cqs_round_streaks) > 20 else ""}')
        return avg_cqs


    def work(self):
        """Main work loop"""
        # Train on the pre-labeled data
        round_num = 0

        if self.prelabel_ratio > 0:
            self.optimize(self.max_optimize_epoch)
            val_loss, val_acc1, val_acc5 = self.validate()
            self.log('val', None, val_loss, val_acc1, val_acc5)
            self.record_validation(0, -1, val_loss, val_acc1, val_acc5)  # Record initial validation results

        val_loss, val_acc1, val_acc5 = self.validate()
        self.log('val', None, val_loss, val_acc1, val_acc5)
        self.record_validation(0, -1, val_loss, val_acc1, val_acc5)  # Record initial validation results

        total_current_money = 0
        stop_entire_run = False
        while round_num < 10 and np.any(self.train_annotation_sum > 1) and total_current_money < self.total_money:
            stop_after_round = False
            round_set = set()

            round_actual_cost = 0  # Actual cost for the current round
            round_question_count = 0 #Number of questions in the current round

            # Reset CQS tracking for the current round
            self._cqs_reset_round()

            # Force cleanup of the old DataLoader
            if hasattr(self, 'optimization_loader'):
                # Close the DataLoader iterator and release worker processes
                if hasattr(self.optimization_loader, '_iterator') and self.optimization_loader._iterator is not None:
                    self.optimization_loader._iterator._shutdown_workers()
                del self.optimization_loader
                import gc
                gc.collect()

            # Ensure train_loader is in a clean state before recomputing priors
            torch.cuda.empty_cache()  # If CUDA is being used
            # Number of questions in the current round

            # Step 1: Recompute the priors
            if self.active_instance or self.active_question:
                self.logger.info('Updating prior for every data point in query pool (%d)' % self.N)
                self.net.eval()
                train_softmax = np.zeros((self.N, self.K), dtype=np.float32)

                with torch.no_grad():
                    for data, _, indices in self.train_loader:
                        data = data.to(self.device)
                        output = self.net(data)
                        softmax = torch.softmax(output, dim=1).cpu().numpy()
                        train_softmax[indices.numpy()] = softmax

                masked_train_softmax = train_softmax * self.train_annotation
                self.train_prior = masked_train_softmax / masked_train_softmax.sum(axis=-1, keepdims=True)
                self.net.train()

            # Determine whether to use discounts based on the ifdiscount parameter
            if self.ifdiscount and hasattr(self, 'discounts'):
                # Use the discount factors if available
                discounts_to_use = self.discounts
            else:
                # If discounts are unavailable or disabled, set all discount factors to 1.0 (no discounting)
                discounts_to_use = np.ones(len(self.costs))

            self.logger.info(discounts_to_use)

            if self.feedback_type == 'full':
                # Full-feedback logic
                scope = np.where(self.train_annotation_sum > 1)[0]

                # Modify the active_instance section in the work method of the Model class
                if self.active_instance :
                    if self.REFINE:
                        argsort = self._refine_rank_samples(scope, self.train_prior)
                    elif self.least_confident:
                        maxprob = np.max(self.train_prior[scope], axis=-1)
                        argsort = np.argsort(maxprob)
                    elif self.entropy:
                        fullent = -np.sum(self.train_prior[scope] * np.log2(self.train_prior[scope]), axis=-1)
                        fullent = np.nan_to_num(fullent)
                        argsort = np.argsort(-fullent)
                    elif self.MS:
                        # Margin Sampling
                        part = np.partition(self.train_prior[scope], -2, axis=1)
                        margin = part[:, -1] - part[:, -2]
                        scores = 1 - margin
                        argsort = np.argsort(-scores)
                    elif self.ent_gradnorm:
                        unlabeled_dataset = Subset(self.train_loader.dataset, scope)
                        unlabeled_loader = DataLoader(
                            unlabeled_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=self.args.num_workers
                        )
                        uncertainty_scores = self.get_uncertainty_ent_gradnorm(unlabeled_loader)
                        print(uncertainty_scores.size())
                        argsort = np.argsort(-uncertainty_scores)
                    elif self.gpal:
                        unlabeled_dataset = Subset(self.train_loader.dataset, scope)
                        unlabeled_loader = DataLoader(
                            unlabeled_dataset,
                            batch_size=self.batch_size,
                            shuffle=False,
                            num_workers=self.args.num_workers)
                        val_acc = self.val_acc if hasattr(self, 'val_acc') else 50.0
                        if hasattr(self, 'optimization_loader') and self.optimization_loader is not None:
                            labeled_loader = self.optimization_loader
                        else:
                            # Fallback: use a small random subset as pseudo-labeled pool
                            labeled_loader = DataLoader(
                                Subset(self.train_loader.dataset, range(50)),
                                batch_size=self.batch_size, shuffle=False,
                                num_workers=self.args.num_workers)
                        uncertainty_scores = self.get_uncertainty_gpal(
                            unlabeled_loader, labeled_loader, val_acc)
                        argsort = np.argsort(-uncertainty_scores.numpy())
                    elif self.joda:
                        unlabeled_dataset = Subset(self.train_loader.dataset, scope)
                        unlabeled_loader = DataLoader(
                            unlabeled_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=self.args.num_workers)
                        uncertainty_scores = self.get_uncertainty_joda(unlabeled_loader)
                        argsort = np.argsort(uncertainty_scores.numpy())
                    elif self.vagery_active:
                        unlabeled_dataset = Subset(self.train_loader.dataset, scope)
                        unlabeled_loader = DataLoader(
                            unlabeled_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=self.args.num_workers)
                        uncertainty_scores = self.get_uncertainty_vagery(unlabeled_loader)
                        argsort = np.argsort(-uncertainty_scores.numpy())
                else:
                    # Random selection
                    argsort = np.arange(len(scope))
                    np.random.shuffle(argsort)

                scope = scope[argsort]

                if self.active_question:
                    train_prior = self.train_prior.copy()
                else:
                    train_prior = self.train_annotation / self.train_annotation_sum[:, np.newaxis]

                if self.ifcost:
                    # Precompute the adjusted cost matrix (for cost-adjustment methods)
                    if self.score_rule == 'MUCAL':
                        # Compute the adjusted cost matrix (N × M), where M is the number of questions
                        improved_costs_matrix = np.zeros((self.N, self.Q.shape[0]))
                        for i in range(self.N):
                            if self.train_annotation_sum[i] == 1:
                                continue
                            # Get the prior distribution of the current sample
                            pr_i = train_prior[i]
                            # Compute p_yes for each question
                            p_yes_i = np.dot(pr_i, self.Q.T)
                            p_no_i = 1 - p_yes_i
                            # Expected cost = (question cost + fixed sample entropy) × (p_no + p_yes × discount factor)
                            sample_question_costs = self._get_sample_question_costs(i)
                            improved_costs_matrix[i] = sample_question_costs * (
                                p_no_i + p_yes_i * discounts_to_use
                            )
                else:
                    improved_costs_matrix = None

                # Precompute the uncertainty (sample entropy) matrix
                self.sample_entropy = self.compute_sample_entropy(train_prior)

                data_count = 0
                round_cost = 0
                round_actual_cost = 0  # Reset the actual cost for the current round
                round_question_count = 0 # Reset the question count for the current round



                for ii in scope:
                    max_questions_per_sample = self.Q.shape[0]
                    question_counter = 0

                    I, J, old_annotation, new_annotation, prior = [], [], [], [], []
                    cost = 0
                    sum_j = 0
                    annotation = np.ones(self.K, dtype=bool)

                    if self.train_annotation_sum[ii] == 1:
                        break

                    while self.train_annotation_sum[ii] > 1:

                        question_counter += 1

                        if question_counter > max_questions_per_sample:
                            self.logger.warning(
                                f"Sample {ii}: Exceeded maximum question limit ({max_questions_per_sample}), forcing termination")

                            forced_label = np.argmax(pr) if len(pr) > 0 else 0
                            self.train_annotation[ii] = False
                            self.train_annotation[ii][forced_label] = True
                            self.train_annotation_sum[ii] = 1
                            break

                        pr = train_prior[ii] * annotation
                        if pr.sum() < 1e-8:
                            pr = annotation * 1.0 / annotation.sum()
                        else:
                            pr = pr / pr.sum()
                        prior.append(pr)

                        qp = np.dot(pr, self.Q.T)
                        mere = np.nan_to_num(-(qp * np.log2(qp) + (1 - qp) * np.log2(1 - qp)))
                        nrc_correct = np.dot(annotation, self.Q.T)
                        nrc_incorrect = np.dot(annotation, (1 - self.Q).T)
                        enrc = qp * nrc_correct + (1 - qp) * nrc_incorrect
                        mernrc = self.train_annotation_sum[ii] - enrc


                        if self.score_rule == 'EIG':
                            score = mere
                        elif self.score_rule == 'EDC':
                            score = mernrc
                        elif self.score_rule == 'EIG-COST':
                            score = mere / self._get_sample_question_costs(ii)
                        else:
                            raise Exception('Unknown score rule: %s' % self.score_rule)

                        if np.all(score == 0):
                            argmax = pr.argmax()
                        else:
                            argmax = score.argmax()

                        question_cost = self._get_pair_cost(ii, argmax)
                        if round_actual_cost + question_cost > self.round_budget_cost:
                            prior.pop()
                            stop_after_round = True
                            break
                        if total_current_money + question_cost > self.total_money:
                            prior.pop()
                            stop_after_round = True
                            stop_entire_run = True
                            break

                        I.append(ii)
                        J.append(argmax)

                        cumulative_pair_cost = np.sum(
                            self._get_sample_question_costs(ii)[J]
                        )
                        batch_actual_cost = cumulative_pair_cost - sum_j
                        sum_j = cumulative_pair_cost
                        round_actual_cost += batch_actual_cost
                        total_current_money += batch_actual_cost


                        # Record the cost of each sample-question pair
                        for j, q_idx in enumerate(J):
                            question_cost = self._get_pair_cost(ii, q_idx)
                            answer = self.Q[q_idx, self.train_label[ii]]
                            self.record_question_cost(round_num, 'full', q_idx, question_cost, answer)

                        answer = self.Q[argmax, self.train_label[ii]]
                        self._cqs_record_query(ii)  # Record CQS: consecutive queries for the same sample
                        old_annotation.append(annotation.copy())
                        if answer == 1:
                            annotation = annotation & self.Q[argmax].astype(bool)
                        else:
                            annotation = annotation & (~self.Q[argmax].astype(bool))
                        new_annotation.append(annotation.copy())
                        self.train_annotation[ii] = annotation
                        self.train_annotation_sum[ii] = annotation.sum()
                        cost += 1


                        # Update entropy
                        if annotation.sum() == 1:
                            self.sample_entropy[ii] = 0.0
                        else:
                            # Recompute entropy
                            updated_prior = train_prior[ii] * annotation
                            probs = updated_prior if annotation.sum() > 1 else pr
                            mask = probs > 1e-8
                            if np.any(mask):
                                valid_probs = probs[mask]
                                entropy = -np.sum(valid_probs * np.log2(valid_probs + 1e-8))
                                self.sample_entropy[ii] = entropy
                            else:
                                self.sample_entropy[ii] = 0.0


                    if J:
                        data_count += 1
                        round_question_count += len(J)
                        round_cost += cost
                        self.record_annotation(I, J, old_annotation, new_annotation, prior)

                    if stop_after_round or round_actual_cost >= self.round_budget_cost or total_current_money >= self.total_money:
                        break

                self.logger.info('Fully labeled %d data points with a round budget of %d' % (data_count, round_cost))
                round_set = round_set.union(scope[:data_count])

            elif self.feedback_type == 'partial':
                # Partial-feedback logic
                self.logger.info('Using partial feedback mode')
                if self.active_question:
                    train_prior = self.train_prior.copy()
                else:
                    train_prior = self.train_annotation / self.train_annotation_sum[:, np.newaxis]

                Q_bool = self.Q.astype(bool)
                not_Q_bool = ~Q_bool

                if self.ifcost:
                    if self.score_rule == 'MUCAL':
                        M = self.Q.shape[0]
                        improved_costs_matrix = np.zeros((self.N, M), dtype=np.float32)

                        active_indices = np.flatnonzero(self.train_annotation_sum > 1)

                        if len(active_indices) > 0:
                            p_yes_active = np.dot(train_prior[active_indices], self.Q.T)
                            p_no_active = 1.0 - p_yes_active

                            base_pair_costs = self._get_cost_matrix(active_indices)
                            improved_costs_matrix[active_indices] = (
                                    base_pair_costs *
                                    (p_no_active + p_yes_active * discounts_to_use[None, :])
                            )
                    else:
                        improved_costs_matrix = self._get_cost_matrix()
                else:
                    improved_costs_matrix = None

                # Precompute scores
                qp = np.dot(train_prior, self.Q.T)
                mere = np.nan_to_num(-(qp * np.log2(qp) + (1 - qp) * np.log2(1 - qp)))
                nrc_correct = np.dot(self.train_annotation, self.Q.T)
                nrc_incorrect = np.dot(self.train_annotation, (1 - self.Q).T)
                enrc = qp * nrc_correct + (1 - qp) * nrc_incorrect
                mernrc = self.train_annotation_sum[:, np.newaxis] - enrc

                self.sample_entropy = self.compute_sample_entropy(train_prior)
                pair_cost_matrix = self._get_cost_matrix()

                global_max_uncertainty = np.max(self.sample_entropy)


                global_max_eig = np.max(mere)
                global_max_improvement = np.max(improved_costs_matrix) if improved_costs_matrix is not None else 1.0


                if self.score_rule == 'EIG':
                    score = mere
                elif self.score_rule == 'EIG-COST':
                    score = mere / pair_cost_matrix
                elif self.score_rule == 'EDC':
                    score = mernrc
                elif self.score_rule == 'EDC-COST':
                    score = mernrc / pair_cost_matrix
                elif self.score_rule in ['HALC', 'HALC-I']:
                    score = self.compute_halc_score(train_prior, use_cost=False)
                elif self.score_rule == 'MUCAL':  # Cost-adjusted EIG
                    if improved_costs_matrix is not None:
                        normalized_score = mere / (global_max_eig + 1e-8)
                        normalized_uncertainty = self.sample_entropy[:, None] / (global_max_uncertainty + 1e-8)
                        normalized_improvement = improved_costs_matrix / (global_max_improvement + 1e-8)

                        if self.uncertainty:
                            score = normalized_uncertainty * normalized_score / (normalized_improvement + 1e-8)
                        else:
                            score = normalized_score / (normalized_improvement + 1e-8)
                    else:
                        normalized_score = mere / (global_max_eig + 1e-8)
                        normalized_uncertainty = self.sample_entropy[:, None] / (global_max_uncertainty + 1e-8)

                        if self.uncertainty:
                            score = normalized_uncertainty * normalized_score
                        else:
                            score = normalized_score
                else:
                    raise Exception('Unknown score rule: %s' % self.score_rule)


                if self.score_rule == 'HALC':
                    selected_pairs = self._halc_poss_select_batch(
                            score, budget=self.round_budget_cost
                        )
                    self.logger.info(
                        'HALC/POSS selected %d candidate sample-query pairs for this round',
                        len(selected_pairs)
                    )
                    (round_cost, round_actual_cost, round_question_count,
                     total_current_money, round_set, halc_stop_round,
                     halc_stop_run) = self._apply_halc_selected_batch(
                        selected_pairs, round_num, train_prior, round_set, total_current_money
                    )
                    stop_after_round = stop_after_round or halc_stop_round
                    stop_entire_run = stop_entire_run or halc_stop_run
                else:
                    argmax = score.argmax(axis=-1)
                    best_score = score[np.arange(score.shape[0]), argmax]

                    # Build the heap
                    heap = []
                    for ii in range(self.N):
                        if self.train_annotation_sum[ii] == 1:
                            continue
                        # Newly added
                        # Find the highest-scoring question that has not been asked
                        asked_set = self.asked_per_sample[ii]
                        # Get the scores of all questions for this sample
                        s = score[ii]
                        # Indices of questions not yet asked
                        unasked = [j for j in range(self.Q.shape[0]) if j not in asked_set]
                        if not unasked:
                            continue  # All questions have already been asked; cannot continue
                        best_j = unasked[np.argmax(s[unasked])]
                        best_s = s[best_j]
                        heappush(heap, (-best_s, ii, best_j))

                    # Query loop
                    session_count = 0
                    round_cost = 0
                    round_actual_cost = 0  # Reset the actual cost for the current round
                    round_question_count = 0  # Reset the question count for the current round



                    if self.hybrid_mode:
                        self.logger.info("Hybrid mode activated: one sample at a time with dynamic stopping.")

                        while round_actual_cost < self.round_budget_cost and len(heap) > 0 and total_current_money < self.total_money:
                            while heap:
                                neg_score, idx, qidx = heappop(heap)

                                if self.train_annotation_sum[idx] == 1:
                                    continue

                                if (idx, qidx) in self.asked_pairs:
                                    continue


                                anno_i = self.train_annotation[idx]

                                q_bool = Q_bool[qidx]
                                has_positive = np.any(anno_i & q_bool)
                                has_negative = np.any(anno_i & not_Q_bool[qidx])
                                if not (has_positive and has_negative):
                                    continue
                                break
                            else:
                                break

                            if self.score_rule == 'MUCAL' and improved_costs_matrix is not None:
                                norm_score_init = mere[idx, qidx] / (global_max_eig + 1e-8)
                                norm_imp_init = improved_costs_matrix[idx, qidx] / (global_max_improvement + 1e-8)
                                initial_inner_ratio =  norm_score_init / (norm_imp_init + 1e-8)

                            else:
                                norm_score_init = mere[idx, qidx] / (global_max_eig + 1e-8)
                                initial_inner_ratio = norm_score_init


                            # Inner loop: ask consecutive questions about the current sample
                            continue_sample = True
                            while continue_sample and round_actual_cost < self.round_budget_cost and total_current_money < self.total_money:
                                # Check the actual cost first; submit the query only if the budget allows it
                                question_cost = self._get_pair_cost(idx, qidx)

                                if round_actual_cost + question_cost > self.round_budget_cost:
                                    stop_after_round = True
                                    break

                                if total_current_money + question_cost > self.total_money:
                                    stop_after_round = True
                                    stop_entire_run = True
                                    break

                                answer = self.Q[qidx, self.train_label[idx]]
                                self._cqs_record_query(idx)  # Record CQS: consecutive queries for the same sample
                                round_actual_cost += question_cost
                                total_current_money += question_cost
                                round_question_count += 1
                                round_cost += 1
                                self.record_question_cost(round_num, 'partial', qidx, question_cost, answer)

                                self.asked_pairs.add((idx, qidx))
                                self.asked_per_sample[idx].add(qidx)

                                old_anno = self.train_annotation[idx].copy()

                                if answer == 1:
                                    new_anno = old_anno & self.Q[qidx].astype(bool)
                                else:
                                    new_anno = old_anno & (~self.Q[qidx].astype(bool))
                                self.train_annotation[idx] = new_anno
                                self.train_annotation_sum[idx] = new_anno.sum()

                                self.record_annotation([idx], [qidx], [old_anno], [new_anno], [self.train_prior[idx]])

                                round_set.add(idx)

                                if self.train_annotation_sum[idx] == 1:
                                    self.logger.debug(f"Sample {idx} fully labeled.")
                                    break

                                new_prior = self.train_prior[idx] * new_anno
                                new_prior = new_prior / new_prior.sum()
                                self.train_prior[idx] = new_prior

                                updated_entropy = self.compute_sample_entropy(self.train_prior, [idx])[0]
                                self.sample_entropy[idx] = updated_entropy

                                if self.score_rule == 'MUCAL' and improved_costs_matrix is not None:
                                    pr_i = self.train_prior[idx]
                                    p_yes_i = np.dot(pr_i, self.Q.T)
                                    p_no_i = 1 - p_yes_i
                                    sample_question_costs = self._get_sample_question_costs(idx)
                                    improved_costs_matrix[idx] = sample_question_costs * (
                                        p_no_i + p_yes_i * discounts_to_use
                                    )

                                pr_i = self.train_prior[idx]
                                qp_i = np.dot(pr_i, self.Q.T)
                                mere_i = np.nan_to_num(
                                    -(qp_i * np.log2(qp_i + 1e-8) + (1 - qp_i) * np.log2(1 - qp_i + 1e-8)))
                                mere[idx] = mere_i

                                anno_i = self.train_annotation[idx].astype(bool)

                                has_positive = Q_bool[:, anno_i].any(axis=1)
                                has_negative = not_Q_bool[:, anno_i].any(axis=1)

                                valid_mask = has_positive & has_negative

                                if self.asked_per_sample[idx]:
                                    valid_mask[list(self.asked_per_sample[idx])] = False

                                valid_questions = np.flatnonzero(valid_mask)

                                if len(valid_questions) == 0:
                                    self.logger.info(f"Sample {idx} has no valid questions left, early terminating.")
                                    pseudo_label = np.argmax(pr_i)
                                    self.train_annotation[idx] = False
                                    self.train_annotation[idx][pseudo_label] = True
                                    self.train_annotation_sum[idx] = 1
                                    break

                                # Compute scores among valid questions
                                if self.score_rule == 'MUCAL':
                                    if improved_costs_matrix is not None:
                                        sample_imp_cost = improved_costs_matrix[idx][valid_questions]
                                        sample_imp_cost = np.clip(sample_imp_cost, 1e-10, None)

                                        mere_valid = mere_i[valid_questions]
                                        if global_max_eig < 1e-10:
                                            norm_score = np.ones_like(mere_valid)
                                        else:
                                            norm_score = mere_valid / (global_max_eig + 1e-8)

                                        norm_imp = sample_imp_cost / (global_max_improvement + 1e-8)

                                        score_valid_inner = (1 + norm_score) / (1 + norm_imp)

                                    else:
                                        mere_valid = mere_i[valid_questions]
                                        if global_max_eig < 1e-10:
                                            norm_score = np.ones_like(mere_valid)
                                        else:
                                            norm_score = mere_valid / (global_max_eig + 1e-8)

                                        score_valid_inner = norm_score
                                else:
                                    raise Exception(f'Unknown score rule for hybrid mode: {self.score_rule}')

                                best_idx_in_valid = np.argmax(score_valid_inner)
                                new_best_inner_score = score_valid_inner[best_idx_in_valid]
                                new_best_qidx = valid_questions[best_idx_in_valid]

                                # Compute the average score of the other samples currently in the heap

                                decay_alpha = self.decay_alpha
                                decay_threshold = initial_inner_ratio * decay_alpha

                                # Determine whether to continue with the current sample
                                if (new_best_inner_score < decay_threshold):
                                    if self.uncertainty:
                                        current_norm_uncertainty = self.sample_entropy[idx] / (
                                                    global_max_uncertainty + 1e-8)
                                        heap_return_score = current_norm_uncertainty * new_best_inner_score
                                    else:
                                        heap_return_score = new_best_inner_score
                                    heappush(heap, (-heap_return_score, idx, new_best_qidx))
                                    self.logger.debug(
                                        f"Sample {idx} inner score {new_best_inner_score:.4f} < threshold {decay_threshold:.4f}, returning to heap.")
                                    continue_sample = False
                                else:
                                    qidx = new_best_qidx
                                    continue

                            if stop_after_round or round_actual_cost >= self.round_budget_cost or total_current_money >= self.total_money:
                                break
                    else:
                        while round_actual_cost < self.round_budget_cost and len(heap) > 0 and total_current_money <= self.total_money:
                            if self.active_question and (not self.active_instance):
                                raise NotImplementedError('Have not thought about this very carefully')

                            mbest = []
                            accepted_batch_cost = 0.0
                            while heap:
                                neg_score, sample, question = heappop(heap)
                                if question in self.asked_per_sample[sample]:
                                    continue

                                question_cost = self._get_pair_cost(sample, question)

                                if round_actual_cost + accepted_batch_cost + question_cost > self.round_budget_cost:
                                    stop_after_round = True
                                    break

                                if total_current_money + accepted_batch_cost + question_cost > self.total_money:
                                    stop_after_round = True
                                    stop_entire_run = True
                                    break

                                mbest.append((neg_score, sample, question))
                                accepted_batch_cost += question_cost

                            if not mbest:
                                break

                            I = [item[1] for item in mbest]
                            J = [item[2] for item in mbest]

                            for sample_idx in I:
                                self._cqs_record_query(sample_idx)

                            for sample, question in zip(I, J):
                                self.asked_per_sample[sample].add(question)

                            pair_costs = self._get_pair_costs(I, J)
                            batch_actual_cost = np.sum(pair_costs)
                            round_actual_cost += batch_actual_cost
                            total_current_money += batch_actual_cost
                            round_question_count += len(J)

                            answers = self.Q[J][np.arange(len(J)), self.train_label[I]]
                            for sample_idx, question_idx, answer in zip(I, J, answers):
                                question_cost = self._get_pair_cost(sample_idx, question_idx)
                                self.record_question_cost(
                                    round_num, 'partial', question_idx, question_cost, answer
                                )

                            anno_if_correct = self.train_annotation[I] * self.Q[J].astype(bool)
                            anno_if_incorrect = self.train_annotation[I] * (1 - self.Q[J].astype(bool))
                            answer = self.Q[J][np.arange(len(J)), self.train_label[I]]
                            answer = answer[:, np.newaxis]
                            new_annotation = answer * anno_if_correct + (1 - answer) * anno_if_incorrect

                            # Record the query
                            self.record_annotation(I, J, self.train_annotation[I], new_annotation, train_prior[I])
                            self.train_annotation[I] = new_annotation
                            self.train_annotation_sum[I] = new_annotation.sum(axis=-1)

                            # Update priors, scores, and related values
                            new_prior = train_prior[I] * new_annotation
                            new_prior = new_prior / new_prior.sum(axis=-1, keepdims=True)
                            train_prior[I] = new_prior

                            # Update the entropy of the queried sample
                            updated_entropy = self.compute_sample_entropy(train_prior, I)
                            self.sample_entropy[I] = updated_entropy

                            # Recompute scores
                            qp_ = np.dot(train_prior[I], self.Q.T)
                            mere_ = np.nan_to_num(-(qp_ * np.log2(qp_) + (1 - qp_) * np.log2(1 - qp_)))
                            nrc_correct_ = np.dot(self.train_annotation[I], self.Q.T)
                            nrc_incorrect_ = np.dot(self.train_annotation[I], (1 - self.Q).T)
                            enrc_ = qp_ * nrc_correct_ + (1 - qp_) * nrc_incorrect_
                            mernrc_ = self.train_annotation_sum[I, np.newaxis] - enrc_
                            pair_costs_subset = self._get_cost_matrix(I)

                            if self.score_rule == 'EIG':
                                score_ = mere_
                            elif self.score_rule == 'EIG-COST':
                                score_ = mere_ / pair_costs_subset
                            elif self.score_rule == 'EDC':
                                score_ = mernrc_
                            elif self.score_rule == 'EDC-COST':
                                score_ = mernrc_ / pair_costs_subset

                            for idx, ii in enumerate(I):
                                if self.train_annotation_sum[ii] == 1:
                                    continue

                                all_scores = score_[idx]
                                asked_set = self.asked_per_sample[ii]

                                unmasked = [q for q in range(self.Q.shape[0]) if q not in asked_set]
                                if not unmasked:
                                    continue

                                best_j = unmasked[np.argmax(all_scores[unmasked])]
                                best_s = all_scores[best_j]
                                heappush(heap, (-best_s, ii, best_j))


                            round_cost += len(mbest)
                            round_set = round_set.union(I)
                            session_count += 1

                            if session_count % 1000 == 0:
                                self.logger.info('Round actual cost so far: %.2f' % round_actual_cost)

                            if stop_after_round or round_actual_cost >= self.round_budget_cost or total_current_money >= self.total_money:
                                break


            self.logger.info('total_current_money %d', total_current_money)

            # Record costs
            self.record_cost(round_num, round_cost, round_actual_cost, round_question_count)

            # Update the optimization dataset
            if hasattr(self, 'optimization_dataset'):
                if hasattr(self.optimization_dataset, 'indices'):
                    current_indices = list(self.optimization_dataset.indices)
                else:
                    current_indices = list(self.optimization_dataset)
            else:
                current_indices = []

            # Merge old and new indices, including indices of samples stopped early
            new_indices = list(set(current_indices) | round_set)

            # Create a new subset
            self.optimization_dataset = Subset(self.train_loader.dataset, new_indices)
            self.optimization_loader = DataLoader(
                self.optimization_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers
            )

            old_num = len(current_indices)
            new_num = len(new_indices)
            self.logger.info('Adding %d new data points into optimization pool' % (new_num - old_num))

            self.total_cost += round_cost
            print("round_cost:", round_cost)
            print("total_cost:", self.total_cost)
            print("round_actual_cost:", round_actual_cost)
            print("total_actual_cost:", self.total_actual_cost)
            self.logger.info('round_cost: %d' % round_cost)
            self.logger.info('total_cost: %d' % self.total_cost)
            self.logger.info('round_actual_cost: %f' % round_actual_cost)
            self.logger.info('total_actual_cost: %f' % self.total_actual_cost)

            # If optimization from scratch is enabled and the reinitialization round has been reached
            if self.optimize_from_scratch and (round_num + 1) % self.reinit_round == 0:
                self.logger.info('Saving network parameters...')
                param_file = os.path.join(self.param_dir, '%s_%d.pth' % (self.tag, self.total_cost))
                torch.save(self.net.state_dict(), param_file)

                self.logger.info('Reinitializing the network...')
                self.reinitialize()

                self.logger.info('Start optimization seriously...')
                self.optimize(self.max_optimize_epoch)

                self.logger.info('Start validation...')
                val_loss, val_acc1, val_acc5 = self.validate()
                self.log('val', None, val_loss, val_acc1, val_acc5)
                self.record_validation(round_num, -1, val_loss, val_acc1, val_acc5)  # Record initial validation results

            elif self.min_optimize_epoch > 0:
                self.logger.info('Start optimization casually...')
                self.optimize(self.min_optimize_epoch)
                self.logger.info('Start validation...')
                val_loss, val_acc1, val_acc5 = self.validate()
                self.log('val', None, val_loss, val_acc1, val_acc5)
                self.record_validation(round_num, -1, val_loss, val_acc1, val_acc5)

            # Record CQS for the current round
            self._cqs_finalize_round(round_num)

            round_num += 1

            if stop_entire_run:
                break

        print("大while结束了")
        print("Final total_cost:", self.total_cost)
        print("Final total_actual_cost:", self.total_actual_cost)

        # Print the cost summary
        cost_summary = self.get_cost_summary()
        self.logger.info("\n" + cost_summary)
        print("\n" + cost_summary)

    def optimize(self, max_epoch):
        """Optimize the network"""
        self.logger.info('Optimizing for %d epochs' % max_epoch)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.learning_rate

        scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=[45, 75],
            gamma=0.1
        )

        for epoch in range(max_epoch):
            self.net.train()
            train_loss, correct, total = 0, 0, 0
            num_batches = 0

            for i, (data, labels, indices) in enumerate(self.optimization_loader):
                if data.size(0) <= 1:
                    continue

                data, labels = data.to(self.device), labels.to(self.device)
                annotation = self.get_annotation_tensor(indices.numpy())

                self.optimizer.zero_grad()
                output = self.net(data)
                loss = loss_func(output, annotation)
                loss.backward()

                # Gradient clipping
                if self.clip_gradient > 0:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip_gradient)

                self.optimizer.step()

                train_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                num_batches += 1

            if num_batches > 0:
                scheduler.step()
                train_loss = train_loss / total
                train_acc = 100. * correct / total
                # Record the learning rate
                current_lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(f'Epoch {epoch}: LR={current_lr:.6f}, Loss={train_loss:.4f}, Acc={train_acc:.2f}%')

            train_loss = train_loss / total
            train_acc = 100. * correct / total

            self.log('train', epoch + 1, train_loss, train_acc)

    def validate(self):
        """Evaluate the network"""
        self.net.eval()
        val_loss, correct, total = 0, 0, 0
        correct5 = 0

        with torch.no_grad():
            for data, labels, _ in self.val_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                output = self.net(data)

                # Compute the loss
                one_hot_labels = torch.zeros_like(output).scatter_(1, labels.view(-1, 1), 1)
                loss = loss_func(output, one_hot_labels)

                val_loss += loss.item() * data.size(0)

                # Compute accuracy
                _, pred1 = output.max(1)
                correct += pred1.eq(labels).sum().item()

                # Top-5 accuracy
                _, pred5 = output.topk(5, 1, True, True)
                correct5 += pred5.eq(labels.view(-1, 1)).sum().item()

                total += labels.size(0)

        val_loss = val_loss / total
        val_acc1 = 100. * correct / total
        val_acc5 = 100. * correct5 / total

        self.val_acc = val_acc1
        return val_loss, val_acc1, val_acc5

    def record_cost(self, round_num, round_cost, actual_cost, question_count):
        """Record the cost for each round"""
        cost_per_question = actual_cost / question_count if question_count > 0 else 0
        cumulative_cost = sum(self.cumulative_costs) + actual_cost

        self.cost_history.append({
            'round': round_num,
            'total_cost': round_cost,
            'actual_cost': actual_cost,
            'question_count': question_count,
            'cost_per_question': cost_per_question,
            'cumulative_cost': cumulative_cost
        })

        self.cumulative_costs.append(actual_cost)
        self.total_actual_cost += actual_cost

        # Write to the cost log file
        with open(self.cost_log_file, 'a') as f:
            f.write(f'{round_num},{round_cost},{actual_cost},{question_count},'
                    f'{cost_per_question:.4f},{cumulative_cost}\n')

        self.logger.info(f'Round {round_num} cost: {actual_cost:.2f} '
                         f'({question_count} questions, avg: {cost_per_question:.4f})')

    def record_question_cost(self, round_num, question_type, question_index, cost, answer):
        """Record the cost of an individual question"""
        key = f"{question_type}_{question_index}"
        if key not in self.cost_by_question_type:
            self.cost_by_question_type[key] = {
                'count': 0,
                'total_cost': 0,
                'type': question_type
            }

        self.cost_by_question_type[key]['count'] += 1
        self.cost_by_question_type[key]['total_cost'] += cost

        # Write question-level cost details to the log file
        with open(self.question_cost_file, 'a') as f:
            f.write(f'{round_num},{question_type},{question_index},{cost},{answer}\n')

    def get_cost_summary(self):
        """Get the cost summary"""
        if not self.cost_history:
            return "No cost data available"

        total_questions = sum(item['question_count'] for item in self.cost_history)
        total_actual_cost = self.total_actual_cost
        avg_cost_per_question = total_actual_cost / total_questions if total_questions > 0 else 0

        summary = [
            "=== Cost Summary ===",
            f"Total rounds: {len(self.cost_history)}",
            f"Total questions asked: {total_questions}",
            f"Total actual cost: {total_actual_cost:.2f}",
            f"Average cost per question: {avg_cost_per_question:.4f}",
            f"Final cumulative cost: {self.cost_history[-1]['cumulative_cost']:.2f}"

        ]

        # Aggregate statistics by question type
        if self.cost_by_question_type:
            summary.append("\n=== Cost by Question Type ===")
            for key, data in sorted(self.cost_by_question_type.items(),
                                    key=lambda x: x[1]['total_cost'], reverse=True)[:10]:
                avg = data['total_cost'] / data['count']
                summary.append(f"{data['type']}: {data['count']} questions, "
                               f"total cost: {data['total_cost']:.2f}, avg: {avg:.4f}")

        return "\n".join(summary)



    def record_validation(self, round_num, epoch, val_loss, val_acc1, val_acc5):
        """Record validation results in a CSV file"""
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self.val_log_file, 'a') as f:
            f.write(f'{timestamp},{round_num},{epoch},{val_loss:.6f},{val_acc1:.4f},{val_acc5:.4f}\n')

