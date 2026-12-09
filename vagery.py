import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from torch.distributions import kl_divergence, Categorical

# ---------- 1. 潜空间 VAE ----------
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
