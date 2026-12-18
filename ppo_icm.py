"""
PPO + Intrinsic Curiosity Module em PyTorch puro.

Arquitetura conforme o artigo:
  - Extrator convolucional phi: Conv 32/64/64, kernel 3x3, stride 1, sem pooling
  - Ator-critico com tronco compartilhado
  - ICM com modelo inverso e modelo forward de 256 unidades,
    L_ICM = (1-lambda) L_I + lambda L_F, lambda = 0.8
  - Recompensa R = r_ext + beta * r_int (Eq. 2), r_int = eta/2 ||z^ - z||^2 Desvios
  (para caber num laptop/CPU)
  - o ICM tem um encoder proprio (mesma arquitetura) em vez de reusar o da politica
  - r_int e normalizado pelo desvio-padrao corrente
  - 4 epocas por atualizacao e minibatch 256
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from grid_env import GridEnv, N_ACTIONS


class Encoder(nn.Module):
    def __init__(self, C, H, W, d=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(C, 32, 3, 1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * H * W, d), nn.ReLU())

    def forward(self, x):
        return self.fc(self.conv(x))


class ActorCritic(nn.Module):
    def __init__(self, C, H, W):
        super().__init__()
        self.phi = Encoder(C, H, W)
        self.actor = nn.Linear(256, N_ACTIONS)
        self.critic = nn.Linear(256, 1)

    def forward(self, x):
        z = self.phi(x)
        return self.actor(z), self.critic(z).squeeze(-1)


class ICM(nn.Module):
    def __init__(self, C, H, W):
        super().__init__()
        self.phi = Encoder(C, H, W)
        self.inverse = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, N_ACTIONS))
        self.forward_m = nn.Sequential(nn.Linear(256 + N_ACTIONS, 256), nn.ReLU(), nn.Linear(256, 256))

    def losses(self, o, a, o2, eta=1.0):
        # features normalizadas (norma L2 = 1): sem isso a escala de z explode
        # e o erro do modelo forward deixa de medir novidade
        z, z2 = F.normalize(self.phi(o), dim=-1), F.normalize(self.phi(o2), dim=-1)
        logits = self.inverse(torch.cat([z, z2], -1))
        L_I = F.cross_entropy(logits, a)
        z2_hat = self.forward_m(torch.cat([z, F.one_hot(a, N_ACTIONS).float()], -1))
        err = 0.5 * eta * ((z2_hat - z2.detach()) ** 2).sum(-1)  # Eq. (4) por amostra
        L_F = err.mean()
        return L_I, L_F, err.detach()


class RunningStd:
    def __init__(self):
        self.n, self.mean, self.M2 = 0, 0.0, 0.0

    def update(self, x):
        for v in np.asarray(x, dtype=np.float64).ravel()[::16]:
            self.n += 1
            d = v - self.mean
            self.mean += d / self.n
            self.M2 += d * (v - self.mean)

    @property
    def std(self):
        return np.sqrt(self.M2 / max(self.n - 1, 1)) + 1e-8


def gae(rew, val, last_val, done, gamma, lam):
    T = len(rew)
    adv = np.zeros_like(rew)
    last = 0
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else val[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + val


def train(grid, start, exit_, max_steps, beta=0.0, total_steps=150_000, seed=0,
          n_envs=16, n_steps=128, epochs=4, mb=256, lr=3e-4, gamma=0.99, lam=0.95,
          clip=0.2, ent=0.01, vf=0.5, max_grad=0.5, eta=1.0, icm_lambda=0.8, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = GridEnv(grid, start, exit_, n_envs, max_steps, seed)
    H, W = grid.shape
    ac = ActorCritic(3, H, W)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    use_icm = beta > 0
    if use_icm:
        # cria o ICM sem mexer no gerador aleatorio da politica: assim PPO e
        # PPO+ICM com a mesma seed recebem exatamente os mesmos sorteios
        # (comparacao justa; sem isso o resultado vira sorte de seed)
        rng_state = torch.get_rng_state()
        torch.manual_seed(seed + 10_000)
        icm = ICM(3, H, W)
        torch.set_rng_state(rng_state)
        opt_icm = torch.optim.Adam(icm.parameters(), lr=lr)

    pos = env.reset()
    curve = []  # (passos, taxa de sucesso no rollout, comprimento medio)
    steps = 0
    t0 = time.time()
    while steps < total_steps:
        P = np.zeros((n_steps, n_envs, 2), np.int64)
        P2 = np.zeros_like(P)
        A = np.zeros((n_steps, n_envs), np.int64)
        LP = np.zeros((n_steps, n_envs), np.float32)
        V = np.zeros((n_steps, n_envs), np.float32)
        R = np.zeros((n_steps, n_envs), np.float32)
        D = np.zeros((n_steps, n_envs), np.float32)
        ep_succ, ep_len = [], []
        for t in range(n_steps):
            with torch.no_grad():
                logits, v = ac(torch.from_numpy(env.obs_from_pos(pos)))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            P[t] = pos
            A[t] = a.numpy()
            LP[t] = dist.log_prob(a).numpy()
            V[t] = v.numpy()
            pos, r, d, nraw, info = env.step(A[t])
            P2[t] = nraw
            R[t] = r
            D[t] = d
            for k in np.where(d)[0]:
                ep_succ.append(info["reached"][k])
                ep_len.append(info["len"][k])
        steps += n_steps * n_envs
        with torch.no_grad():
            _, last_v = ac(torch.from_numpy(env.obs_from_pos(pos)))

        flatP, flatP2, flatA = P.reshape(-1, 2), P2.reshape(-1, 2), A.reshape(-1)
        O = torch.from_numpy(env.obs_from_pos(flatP))
        O2 = torch.from_numpy(env.obs_from_pos(flatP2))
        At = torch.from_numpy(flatA)
        r_int_mean = 0.0
        if use_icm:
            with torch.no_grad():
                _, _, err = icm.losses(O, At, O2, eta)
            err = err.numpy()
            # r_int padronizado no lote (media 0, desvio 1): estados mais
            # "surpreendentes" que a media ganham bonus, os conhecidos ganham
            # penalidade. Media zero => nao compensa prolongar o episodio so
            # para acumular bonus (mitigacao de reward hacking, Sec. 7).
            r_int = np.clip((err - err.mean()) / (err.std() + 1e-8), -3.0, 3.0).reshape(n_steps, n_envs)
            r_int_mean = float(np.abs(r_int).mean())
            R = (R + beta * r_int).astype(np.float32)

        adv, ret = gae(R, V, last_v.numpy(), D, gamma, lam)
        advT = torch.from_numpy(adv.reshape(-1))
        retT = torch.from_numpy(ret.reshape(-1))
        LPT = torch.from_numpy(LP.reshape(-1))
        N = len(flatA)
        for ep in range(epochs):
            perm = torch.randperm(N)
            for s in range(0, N, mb):
                i = perm[s:s + mb]
                logits, v = ac(O[i])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(At[i])
                ratio = (lp - LPT[i]).exp()
                ad = advT[i]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                vl = F.mse_loss(v, retT[i])
                loss = pl + vf * vl - ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), max_grad)
                opt.step()
                if use_icm and ep == 0:  # ICM: 1 epoca por atualizacao (custo de CPU)
                    L_I, L_F, _unused = icm.losses(O[i], At[i], O2[i], eta)
                    l_icm = (1 - icm_lambda) * L_I + icm_lambda * L_F
                    opt_icm.zero_grad()
                    l_icm.backward()
                    opt_icm.step()

        sr = float(np.mean(ep_succ)) if ep_succ else 0.0
        ml = float(np.mean(ep_len)) if ep_len else float(max_steps)
        curve.append((steps, sr, ml, r_int_mean))
        if len(curve) % 10 == 0:
            log(f"    passos={steps:>7} sucesso={sr:.2f} compr={ml:6.1f} r_int={r_int_mean:.3f} ({time.time()-t0:.0f}s)")
    return ac, curve, env.visits.copy()


def rollout_eval(grid, start, exit_, max_steps, policy=None, n_episodes=100, seed=123):
    """Roda n episodios (politica estocastica, ou aleatoria se policy=None).
    Devolve: taxa de sucesso, comprimento medio, mapa de visitas tau(v) e
    rho(v) = fracao dos episodios que passaram por v."""
    env = GridEnv(grid, start, exit_, 16, max_steps, seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    H, W = grid.shape
    pos = env.reset()
    ep_cells = [set([tuple(start)]) for _ in range(16)]
    pass_count = np.zeros((H, W))
    succ, lens = [], []
    while len(succ) < n_episodes:
        if policy is None:
            a = rng.integers(0, 5, size=16)
        else:
            with torch.no_grad():
                logits, _ = policy(torch.from_numpy(env.obs_from_pos(pos)))
                a = torch.distributions.Categorical(logits=logits).sample().numpy()
        pos, r, d, nraw, info = env.step(a)
        for k in range(16):
            ep_cells[k].add(tuple(nraw[k]))
            if d[k]:
                if len(succ) < n_episodes:
                    succ.append(info["reached"][k])
                    lens.append(info["len"][k])
                    for c in ep_cells[k]:
                        pass_count[c] += 1
                ep_cells[k] = set([tuple(start)])
    return float(np.mean(succ)), float(np.mean(lens)), env.visits.copy(), pass_count / n_episodes
