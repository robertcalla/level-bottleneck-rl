"""
Ambiente de grade vetorizado (N copias em paralelo), equivalente em Python
ao que o Godot exportaria: matriz G em {0,1}^{HxW} + canais extras.

Observacao:
  canal 0: paredes (G)
  canal 1: posicao do agente (one-hot)
  canal 2: saida (one-hot)
Acoes: 0=norte 1=sul 2=leste 3=oeste 4=parado
Recompensa extrinseca: +1 ao chegar na saida.
"""
import numpy as np

DELTAS = np.array([[-1, 0], [1, 0], [0, 1], [0, -1], [0, 0]])
N_ACTIONS = 5


class GridEnv:
    def __init__(self, grid, start, exit_, n_envs, max_steps, seed=0):
        self.grid = grid.astype(bool)
        self.H, self.W = grid.shape
        self.start = np.array(start)
        self.exit = np.array(exit_)
        self.n = n_envs
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.pos = np.tile(self.start, (self.n, 1))
        self.t = np.zeros(self.n, dtype=np.int64)
        self.visits = np.zeros((self.H, self.W), dtype=np.int64)  # tau(v) acumulado

    def obs_from_pos(self, pos):
        n = len(pos)
        o = np.zeros((n, 3, self.H, self.W), dtype=np.float32)
        o[:, 0] = self.grid
        o[np.arange(n), 1, pos[:, 0], pos[:, 1]] = 1.0
        o[:, 2, self.exit[0], self.exit[1]] = 1.0
        return o

    def reset(self):
        self.pos[:] = self.start
        self.t[:] = 0
        return self.pos.copy()

    def step(self, actions):
        new = self.pos + DELTAS[actions]
        blocked = self.grid[new[:, 0], new[:, 1]]
        new[blocked] = self.pos[blocked]
        self.t += 1
        reached = (new == self.exit).all(1)
        timeout = self.t >= self.max_steps
        done = reached | timeout
        reward = reached.astype(np.float32)
        np.add.at(self.visits, (new[:, 0], new[:, 1]), 1)
        next_raw = new.copy()  # proximo estado verdadeiro (usado pelo ICM)
        info = {"reached": reached.copy(), "len": self.t.copy()}
        new[done] = self.start
        self.t[done] = 0
        self.pos = new
        return self.pos.copy(), reward, done, next_raw, info
