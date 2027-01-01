"""NumPy-only reference implementation of the experiment program described in
"基于PPO的机器人避障设计与实验毕业论文写作思路" (PPO mobile-robot obstacle avoidance).

It reproduces the document's MDP formulation:
  state  : robot pose/velocity + 16-beam lidar obstacle distances + goal polar info
  action : continuous (linear velocity v, angular velocity w)  [PPO / APF]
           discrete action grid                               [DQN baseline]
  reward : composite = progress + goal + collision + deviation + smoothness + step
           single    = goal + collision + step  (ablation A: no shaping)

Everything is implemented from scratch on top of numpy so the experiment is
runnable without PyTorch / Gazebo / PyBullet / gym.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
ENV_CFG = dict(arena=5.0, robot_r=0.22, dt=0.1, max_steps=250,
               v_max=0.6, w_max=1.6, n_beams=16, lidar_max=3.0, goal_r=0.30)

SCENARIOS = {
    # three-tier scenario ladder from section 4.4 of the document
    "S1": dict(name="简单静态障碍", k=3, rmin=0.45, rmax=0.60, n_dyn=0),
    "S2": dict(name="复杂多障碍", k=10, rmin=0.30, rmax=0.55, n_dyn=0),
    "S3": dict(name="动态障碍干扰", k=6, rmin=0.30, rmax=0.50, n_dyn=3),
}

REWARDS = {
    # section 3.2: 复合奖励 (靠近目标 / 碰撞 / 偏离路径 / 平稳运动 / 时间)
    "full": dict(progress=6.0, goal=60.0, collision=-25.0, step=-0.05,
                 smooth=0.08, deviate=0.15),
    # ablation A: 单一奖励 (only sparse task reward)
    "single": dict(progress=0.0, goal=60.0, collision=-25.0, step=-0.05,
                   smooth=0.0, deviate=0.0),
}

OBS_DIM = ENV_CFG["n_beams"] + 5  # 16 lidar + goal dist/cos/sin + v + w = 21


# --------------------------------------------------------------------------
# vectorised environment
# --------------------------------------------------------------------------
class AOAEnv:
    def __init__(self, n_envs=32, scenario="S1", reward="full", seed=0, cfg=None):
        self.cfg = dict(ENV_CFG if cfg is None else {**ENV_CFG, **cfg})
        self.sc = SCENARIOS[scenario]
        self.rw = REWARDS[reward]
        self.scenario = scenario
        self.n = int(n_envs)
        self.K = self.sc["k"]
        self.rng = np.random.default_rng(seed)
        self.beam_ang = np.arange(self.cfg["n_beams"]) * 2 * np.pi / self.cfg["n_beams"]

        n = self.n
        self.pos = np.zeros((n, 2))
        self.th = np.zeros(n)
        self.start = np.zeros((n, 2))
        self.goal = np.zeros((n, 2))
        self.obs_p = np.zeros((n, self.K, 2))
        self.obs_v = np.zeros((n, self.K, 2))
        self.obs_r = np.zeros((n, self.K))
        self.prev_a = np.zeros((n, 2))
        self.t = np.zeros(n, dtype=np.int64)
        self.path = np.zeros(n)
        self.ep_ret = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=np.int64)
        self.smooth_acc = np.zeros(n)
        self.done_all = np.zeros(n, dtype=bool)
        self.reset(np.arange(n))

    # ---------------- episode initialisation ----------------
    def reset(self, idx):
        if len(idx) == 0:
            return
        rng = self.rng
        A = self.cfg["arena"] - self.cfg["robot_r"] - 0.1
        # robot start
        p = rng.uniform(-A, A, size=(len(idx), 2))
        # goal: far enough away, inside arena
        g = np.zeros_like(p)
        for _ in range(200):
            g = rng.uniform(-A, A, size=(len(idx), 2))
            far = np.linalg.norm(g - p, axis=1) > 5.0
            g[~far] = p[~far] + 99.0  # resample next loop
            if far.all():
                break
        # obstacles with clearance from start / goal / each other
        op = rng.uniform(-(A - 0.4), A - 0.4, size=(len(idx), self.K, 2))
        orr = rng.uniform(self.sc["rmin"], self.sc["rmax"], size=(len(idx), self.K))
        for _ in range(60):
            ok = np.ones(len(idx), dtype=bool)
            d_start = np.linalg.norm(op - p[:, None, :], axis=2)
            d_goal = np.linalg.norm(op - g[:, None, :], axis=2)
            ok &= (d_start > orr + 0.9).all(axis=1)
            ok &= (d_goal > orr + 0.7).all(axis=1)
            for i in range(self.K):
                for j in range(i + 1, self.K):
                    sep = np.linalg.norm(op[:, i] - op[:, j], axis=1)
                    ok &= sep > (orr[:, i] + orr[:, j] + 0.15)
            if ok.all():
                break
            bad = ~ok
            m = int(bad.sum())
            op[bad] = rng.uniform(-(A - 0.4), A - 0.4, size=(m, self.K, 2))
            orr[bad] = rng.uniform(self.sc["rmin"], self.sc["rmax"], size=(m, self.K))

        ov = np.zeros((len(idx), self.K, 2))
        nd = self.sc["n_dyn"]
        if nd > 0:
            sp = rng.uniform(0.30, 0.55, size=(len(idx), nd))
            ang = rng.uniform(-np.pi, np.pi, size=(len(idx), nd))
            ov[:, :nd, 0] = sp * np.cos(ang)
            ov[:, :nd, 1] = sp * np.sin(ang)

        self.pos[idx] = p
        self.start[idx] = p
        self.goal[idx] = g
        self.obs_p[idx] = op
        self.obs_r[idx] = orr
        self.obs_v[idx] = ov
        self.th[idx] = np.arctan2(g[:, 1] - p[:, 1], g[:, 0] - p[:, 0])
        self.prev_a[idx] = 0.0
        self.t[idx] = 0
        self.path[idx] = 0.0
        self.ep_ret[idx] = 0.0
        self.ep_len[idx] = 0
        self.smooth_acc[idx] = 0.0
        self.done_all[idx] = False

    # ---------------- observation ----------------
    def _lidar(self):
        ang = self.th[:, None] + self.beam_ang[None, :]          # n,B
        d = np.stack([np.cos(ang), np.sin(ang)], axis=-1)        # n,B,2
        f = self.pos[:, None, :] - self.obs_p                    # n,K,2
        fdotd = np.einsum("nkc,nbc->nbk", f, d)                  # n,B,K
        ff = np.einsum("nkc,nkc->nk", f, f) - self.obs_r ** 2     # n,K
        disc = fdotd ** 2 - ff[:, None, :]
        t = -fdotd - np.sqrt(np.maximum(disc, 0.0))
        t = np.where((disc > 0) & (t > 0), t, np.inf)
        tmin = t.min(axis=2)                                     # n,B
        # walls
        A = self.cfg["arena"]
        with np.errstate(divide="ignore", invalid="ignore"):
            tw = np.where(d > 1e-9, (A - self.pos[:, None, :][..., 0:1]) / np.where(d > 1e-9, d, 1.0),
                          (-A - self.pos[:, None, :][..., 0:1]) / np.where(d < -1e-9, d, 1.0))
            twy = np.where(d[..., 1:2] > 1e-9, (A - self.pos[:, None, :][..., 1:2]) / np.where(d[..., 1:2] > 1e-9, d[..., 1:2], 1.0),
                           (-A - self.pos[:, None, :][..., 1:2]) / np.where(d[..., 1:2] < -1e-9, d[..., 1:2], 1.0))
            tw = np.concatenate([tw, twy], axis=2)
        twin = np.min(np.where(tw > 0, tw, np.inf), axis=2)      # n,B
        return np.minimum(np.minimum(tmin, twin), self.cfg["lidar_max"])

    def obs(self):
        lid = self._lidar() / self.cfg["lidar_max"]
        dvec = self.goal - self.pos
        dist = np.linalg.norm(dvec, axis=1)
        bearing = np.arctan2(dvec[:, 1], dvec[:, 0]) - self.th
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        state = np.concatenate([
            lid,
            (dist / (2 * self.cfg["arena"]))[:, None],
            np.cos(bearing)[:, None], np.sin(bearing)[:, None],
            (self.prev_a[:, 0] / self.cfg["v_max"])[:, None],
            (self.prev_a[:, 1] / self.cfg["w_max"])[:, None],
        ], axis=1)
        return state.astype(np.float64)

    # ---------------- dynamics ----------------
    def step(self, a):
        cfg = self.cfg
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        v = (a[:, 0] + 1.0) * 0.5 * cfg["v_max"]
        w = a[:, 1] * cfg["w_max"]

        # move dynamic obstacles (bouncing)
        nd = self.sc["n_dyn"]
        if nd > 0:
            self.obs_p[:, :nd] += self.obs_v[:, :nd] * cfg["dt"]
            lim = cfg["arena"] - self.obs_r[:, :nd] - 0.05
            hit = np.abs(self.obs_p[:, :nd]) > lim[..., None]
            self.obs_v[:, :nd] = np.where(hit, -self.obs_v[:, :nd], self.obs_v[:, :nd])
            self.obs_p[:, :nd] = np.clip(self.obs_p[:, :nd], -lim[..., None], lim[..., None])

        d_prev = np.linalg.norm(self.goal - self.pos, axis=1)
        self.th = self.th + w * cfg["dt"]
        self.pos = self.pos + np.stack([v * np.cos(self.th), v * np.sin(self.th)], axis=1) * cfg["dt"]
        step_len = v * cfg["dt"]
        self.path += step_len
        self.t += 1
        self.ep_len += 1

        d_now = np.linalg.norm(self.goal - self.pos, axis=1)

        # collisions
        wall = np.abs(self.pos).max(axis=1) > (cfg["arena"] - cfg["robot_r"])
        dd = np.linalg.norm(self.obs_p - self.pos[:, None, :], axis=2)
        hit_obs = (dd < (self.obs_r + cfg["robot_r"])).any(axis=1)
        collide = wall | hit_obs
        reached = d_now < cfg["goal_r"]
        timeout = self.t >= cfg["max_steps"]

        # composite reward
        rw = self.rw
        prog = d_prev - d_now
        smooth = ((v - self.prev_a[:, 0]) / cfg["v_max"]) ** 2 + \
                 ((w - self.prev_a[:, 1]) / cfg["w_max"]) ** 2
        gv = self.goal - self.start
        gl = np.linalg.norm(gv, axis=1) + 1e-9
        lat = np.abs((self.pos - self.start)[:, 0] * gv[:, 1] - (self.pos - self.start)[:, 1] * gv[:, 0]) / gl
        deviate = np.clip(lat - 0.25, 0.0, 1.0)
        r = (rw["progress"] * prog + rw["step"]
             - rw["smooth"] * smooth - rw["deviate"] * deviate)
        r = r + np.where(reached, rw["goal"], 0.0) + np.where(collide, rw["collision"], 0.0)

        done = collide | reached | timeout
        self.ep_ret += r
        self.smooth_acc += np.abs(w - self.prev_a[:, 1]) / cfg["w_max"]
        self.prev_a = np.stack([v, w], axis=1)

        finished = np.where(done)[0]
        info = {"success": [], "collision": [], "timeout": [], "ret": [],
                "len": [], "steps": [], "smooth": [], "idx": finished}
        for i in finished:
            info["success"].append(bool(reached[i]))
            info["collision"].append(bool(collide[i]))
            info["timeout"].append(bool(timeout[i] and not reached[i] and not collide[i]))
            info["ret"].append(float(self.ep_ret[i]))
            info["len"].append(float(self.path[i]))
            info["steps"].append(int(self.ep_len[i]))
            info["smooth"].append(float(self.smooth_acc[i] / max(1, self.ep_len[i])))
        # 自动重置前保存终止瞬间的位置，供轨迹绘制使用
        info["final_pos"] = self.pos[finished].copy() if len(finished) else np.zeros((0, 2))
        if len(finished):
            self.reset(finished)
        return self.obs(), r, done, info


# --------------------------------------------------------------------------
# tiny MLP + Adam (numpy)
# --------------------------------------------------------------------------
def mlp_init(rng, sizes, scale=1.0):
    return [(rng.normal(0.0, scale * np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1])),
             np.zeros(sizes[i + 1])) for i in range(len(sizes) - 1)]


def mlp_forward(params, x, out_act=None):
    acts = [x]
    h = x
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = np.tanh(h)
        acts.append(h)
    return h, acts


def mlp_backward(params, acts, dout):
    grads = []
    d = dout
    for i in range(len(params) - 1, -1, -1):
        W, _ = params[i]
        grads.append((acts[i].T @ d, d.sum(axis=0)))
        if i > 0:
            d = (d @ W.T) * (1.0 - acts[i] ** 2)
    return grads[::-1]


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [[np.zeros_like(p[0]), np.zeros_like(p[1])] for p in params]
        self.v = [[np.zeros_like(p[0]), np.zeros_like(p[1])] for p in params]
        self.t = 0
        self.lr0 = lr

    def step(self, params, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        for pi, (p, g) in enumerate(zip(params, grads)):
            for j in range(2):
                self.m[pi][j] = self.b1 * self.m[pi][j] + (1 - self.b1) * g[j]
                self.v[pi][j] = self.b2 * self.v[pi][j] + (1 - self.b2) * g[j] ** 2
                mh = self.m[pi][j] / (1 - self.b1 ** self.t)
                vh = self.v[pi][j] / (1 - self.b2 ** self.t)
                p[j][...] = p[j] - lr * mh / (np.sqrt(vh) + self.eps)


class RunningNorm:
    def __init__(self, dim, clip=10.0):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4
        self.clip = clip

    def update(self, x):
        bm = x.mean(axis=0)
        bv = x.var(axis=0)
        bc = x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x, update=False):
        if update:
            self.update(x)
        z = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(z, -self.clip, self.clip)


# --------------------------------------------------------------------------
# PPO
# --------------------------------------------------------------------------
class PPO:
    def __init__(self, obs_dim=OBS_DIM, act_dim=2, hidden=(64, 64), lr=3e-4,
                 gamma=0.99, lam=0.95, clip=0.2, epochs=10, mb=256, ent=0.003,
                 vf=0.5, obs_norm=True, adv_norm=True, seed=0, log_std=-0.5,
                 tanh_squash=True, lr_anneal=True):
        rng = np.random.default_rng(seed)
        self.policy = mlp_init(rng, [obs_dim, *hidden, act_dim])
        self.value = mlp_init(rng, [obs_dim, *hidden, 1])
        self.log_std = np.full(act_dim, log_std)
        self.p_opt = Adam(self.policy, lr=lr)
        self.v_opt = Adam(self.value, lr=lr)
        self.s_m = np.zeros_like(self.log_std)
        self.s_v = np.zeros_like(self.log_std)
        self.s_t = 0
        self.rng = np.random.default_rng(seed + 7)
        self.cfg = dict(gamma=gamma, lam=lam, clip=clip, epochs=epochs, mb=mb,
                        ent=ent, vf=vf, adv_norm=adv_norm, lr_anneal=lr_anneal)
        self.norm = RunningNorm(obs_dim) if obs_norm else None
        self.tanh_squash = tanh_squash
        self.lr0 = lr
        self.squash_c = np.log(1 - np.tanh(1.0) ** 2 + 1e-6)
        self.updates = 0
        self.ent_grad = np.zeros_like(self.log_std)

    def _logstd_step(self, g, lr):
        self.s_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.s_m = b1 * self.s_m + (1 - b1) * g
        self.s_v = b2 * self.s_v + (1 - b2) * g ** 2
        mh = self.s_m / (1 - b1 ** self.s_t)
        vh = self.s_v / (1 - b2 ** self.s_t)
        self.log_std -= lr * mh / (np.sqrt(vh) + eps)
        np.clip(self.log_std, -1.6, 0.5, out=self.log_std)

    def _prep(self, obs, update_norm=False):
        if self.norm is not None:
            return self.norm(obs, update=update_norm)
        return obs

    def act(self, obs, deterministic=False, update_norm=False):
        # 评估时默认冻结观测归一化统计（update_norm=False），保证同一模型的结果可复现；
        # 训练采样时显式传 update_norm=True
        x = self._prep(obs, update_norm=update_norm)
        mean, _ = mlp_forward(self.policy, x)
        std = np.exp(self.log_std)[None, :]
        if deterministic:
            u = mean
        else:
            u = mean + std * self.rng.standard_normal(mean.shape)
        a = np.tanh(u) if self.tanh_squash else np.clip(u, -1, 1)
        val, _ = mlp_forward(self.value, x)
        lp = -0.5 * ((u - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)
        if self.tanh_squash:
            lp = lp - np.log(1 - a ** 2 + 1e-6)
        return a, lp.sum(axis=1), val[:, 0]

    def _logp_ent(self, x, a):
        mean, _ = mlp_forward(self.policy, x)
        std = np.exp(self.log_std)[None, :]
        if self.tanh_squash:
            u = np.arctanh(np.clip(a, -0.999999, 0.999999))
            lp = -0.5 * ((u - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi) \
                 - np.log(1 - a ** 2 + 1e-6)
        else:
            lp = -0.5 * ((a - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)
        return lp.sum(axis=1), 0.5 * (np.log(2 * np.pi * np.e) + 2 * self.log_std).sum()

    def update(self, obs, act, logp_old, adv, ret):
        cfg = self.cfg
        x_all = self._prep(obs)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if cfg["adv_norm"] else adv
        n = len(obs)
        idx = np.arange(n)
        stats = {}
        for ep in range(cfg["epochs"]):
            np.random.shuffle(idx)
            for s in range(0, n, cfg["mb"]):
                b = idx[s:s + cfg["mb"]]
                x, a, lp_o, ad, rt = x_all[b], act[b], logp_old[b], adv[b], ret[b]
                lp, ent = self._logp_ent(x, a)
                ratio = np.exp(lp - lp_o)
                unclipped = ratio * ad
                clipped = np.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad
                pi_loss = -np.minimum(unclipped, clipped).mean()

                mean, acts_p = mlp_forward(self.policy, x)
                std = np.exp(self.log_std)[None, :]
                if self.tanh_squash:
                    u = np.arctanh(np.clip(a, -0.999999, 0.999999))
                    d_lp_du = (u - mean) / (std ** 2)
                else:
                    d_lp_du = (a - mean) / (std ** 2)
                d_pi = -np.where(unclipped <= clipped, ratio, 0.0)[:, None] * ad[:, None] * d_lp_du / len(b)
                g_pi = mlp_backward(self.policy, acts_p, d_pi)
                # gradient through the (state independent) log_std of the Gaussian
                d_lp_dlogstd = (u - mean) ** 2 / (std ** 2) - 1.0
                g_logstd = ((-np.where(unclipped <= clipped, ratio, 0.0)[:, None]
                             * ad[:, None]) * d_lp_dlogstd).mean(axis=0)

                vpred, acts_v = mlp_forward(self.value, x)
                vpred = vpred[:, 0]
                d_v = (2.0 * (vpred - rt) / len(b))[:, None] * cfg["vf"]
                g_v = mlp_backward(self.value, acts_v, d_v)

                self.p_opt.step(self.policy, g_pi)
                self.v_opt.step(self.value, g_v)
                # entropy bonus H = sum(0.5*log(2*pi*e*sigma^2)); d(-ent*H)/d log_std = -ent
                self._logstd_step(g_logstd - cfg["ent"] * np.ones_like(self.log_std), self.p_opt.lr * 0.1)
                stats = dict(pi=float(pi_loss), v=float(((vpred - rt) ** 2).mean()), ent=float(ent))
        self.updates += 1
        return stats


# --------------------------------------------------------------------------
# DQN baseline (discrete action grid)
# --------------------------------------------------------------------------
DQN_ACTIONS = np.array([[0.0, -1.2], [0.0, 0.0], [0.0, 1.2],
                        [0.5, -1.2], [0.5, 0.0], [0.5, 1.2],
                        [1.0, -1.2], [1.0, 0.0], [1.0, 1.2]], dtype=np.float64)
# note: normalised action in [-1,1]; a[0]=1.0 -> full forward speed


class DQN:
    def __init__(self, obs_dim=OBS_DIM, n_act=len(DQN_ACTIONS), hidden=(64, 64),
                 lr=1e-3, gamma=0.99, buffer=100_000, batch=128, seed=0,
                 eps_start=1.0, eps_end=0.05, eps_decay_steps=30_000,
                 target_sync=500, train_every=2, obs_norm=True):
        rng = np.random.default_rng(seed)
        self.q = mlp_init(rng, [obs_dim, *hidden, n_act])
        self.qt = [(W.copy(), b.copy()) for W, b in self.q]
        self.opt = Adam(self.q, lr=lr)
        self.cfg = dict(gamma=gamma, batch=batch, target_sync=target_sync, train_every=train_every)
        self.cap = buffer
        self.buf_o = np.zeros((buffer, obs_dim))
        self.buf_a = np.zeros(buffer, dtype=np.int64)
        self.buf_r = np.zeros(buffer)
        self.buf_o2 = np.zeros((buffer, obs_dim))
        self.buf_d = np.zeros(buffer)
        self.ptr = 0
        self.size = 0
        self.steps = 0
        self.train_steps = 0
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay_steps
        self.norm = RunningNorm(obs_dim) if obs_norm else None
        self.rng = np.random.default_rng(seed + 999)
        self.losses = []

    def _prep(self, obs, update_norm=False):
        if self.norm is not None:
            return self.norm(obs, update=update_norm)
        return obs

    @property
    def epsilon(self):
        f = min(1.0, self.steps / self.eps_decay)
        return self.eps_start + f * (self.eps_end - self.eps_start)

    def act(self, obs, deterministic=False, update_norm=False):
        # 同上：评估冻结归一化统计
        x = self._prep(obs, update_norm=update_norm)
        q, _ = mlp_forward(self.q, x)
        if deterministic:
            return DQN_ACTIONS[q.argmax(axis=1)]
        eps = self.epsilon
        greedy = q.argmax(axis=1)
        rand = self.rng.integers(0, len(DQN_ACTIONS), size=len(obs))
        pick = np.where(self.rng.random(len(obs)) < eps, rand, greedy)
        return DQN_ACTIONS[pick]

    def store(self, o, a_idx, r, o2, d):
        i = self.ptr
        self.buf_o[i] = o
        self.buf_a[i] = a_idx
        self.buf_r[i] = r
        self.buf_o2[i] = o2
        self.buf_d[i] = d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def learn(self):
        if self.size < 5000:
            return None
        self.steps += 1
        if self.steps % self.cfg["train_every"]:
            return None
        b = self.rng.integers(0, self.size, size=self.cfg["batch"])
        x = self._prep(self.buf_o[b])
        x2 = self._prep(self.buf_o2[b])
        a = self.buf_a[b]
        r = self.buf_r[b]
        d = self.buf_d[b]
        q, acts = mlp_forward(self.q, x)
        qt, _ = mlp_forward(self.qt, x2)
        target = r + self.cfg["gamma"] * (1 - d) * qt.max(axis=1)
        pred = q[np.arange(len(b)), a]
        dq = np.zeros_like(q)
        dq[np.arange(len(b)), a] = (2.0 * (pred - target) / len(b))
        g = mlp_backward(self.q, acts, dq)
        self.opt.step(self.q, g)
        loss = float(((pred - target) ** 2).mean())
        self.losses.append(loss)
        self.train_steps += 1
        if self.train_steps % self.cfg["target_sync"] == 0:
            self.qt = [(W.copy(), b.copy()) for W, b in self.q]
        return loss


# --------------------------------------------------------------------------
# Artificial potential field baseline
# --------------------------------------------------------------------------
class APF:
    def __init__(self, k_att=1.0, k_rep=1.2, rho0=1.4, k_yaw=2.0, cfg=None):
        self.k_att, self.k_rep, self.rho0, self.k_yaw = k_att, k_rep, rho0, k_yaw
        self.cfg = dict(ENV_CFG if cfg is None else {**ENV_CFG, **cfg})

    def act(self, env):
        cfg = self.cfg
        to_goal = env.goal - env.pos
        dist = np.linalg.norm(to_goal, axis=1) + 1e-9
        F = self.k_att * to_goal / dist[:, None]
        rel = env.pos[:, None, :] - env.obs_p
        dd = np.linalg.norm(rel, axis=2) + 1e-9
        surf = dd - env.obs_r
        active = surf < self.rho0
        mag = np.where(active, self.k_rep * (1.0 / np.maximum(surf, 1e-3) - 1.0 / self.rho0), 0.0)
        F = F + np.sum(mag[..., None] * rel / dd[..., None], axis=1)
        # wall repulsion
        A = cfg["arena"] - cfg["robot_r"]
        for d in range(2):
            near_hi = (A - env.pos[:, d]) < self.rho0
            near_lo = (env.pos[:, d] + A) < self.rho0
            F[:, d] += np.where(near_hi, self.k_rep * (1.0 / np.maximum(A - env.pos[:, d], 1e-3) - 1.0 / self.rho0), 0.0)
            F[:, d] -= np.where(near_lo, self.k_rep * (1.0 / np.maximum(env.pos[:, d] + A, 1e-3) - 1.0 / self.rho0), 0.0)
        desired = np.arctan2(F[:, 1], F[:, 0])
        err = (desired - env.th + np.pi) % (2 * np.pi) - np.pi
        w = np.clip(self.k_yaw * err, -cfg["w_max"], cfg["w_max"]) / cfg["w_max"]
        speed = cfg["v_max"] * np.clip(np.cos(err), 0.0, 1.0) * np.clip(np.linalg.norm(F, axis=1), 0.0, 1.0)
        v = 2.0 * speed / cfg["v_max"] - 1.0
        return np.stack([np.clip(v, -1, 1), w], axis=1)


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def evaluate(act_fn, scenario, reward="full", n_episodes=200, seed=12345,
             n_envs=32, max_steps=None, env_cfg=None):
    cfg = dict(ENV_CFG if env_cfg is None else {**ENV_CFG, **env_cfg})
    if max_steps:
        cfg["max_steps"] = max_steps
    env = AOAEnv(n_envs=min(n_envs, n_episodes), scenario=scenario, reward=reward,
                 seed=seed, cfg=cfg)
    res = dict(success=0, collision=0, timeout=0, ret=[], len=[], steps=[], smooth=[])
    done_eps = 0
    while done_eps < n_episodes:
        a = act_fn(env)
        _, _, _, info = env.step(a)
        k = len(info["idx"])
        if k:
            res["success"] += int(np.sum(info["success"]))
            res["collision"] += int(np.sum(info["collision"]))
            res["timeout"] += int(np.sum(info["timeout"]))
            res["ret"] += info["ret"]
            res["len"] += info["len"]
            res["steps"] += info["steps"]
            res["smooth"] += info["smooth"]
            done_eps += k
    out = dict(
        episodes=n_episodes,
        success_rate=res["success"] / n_episodes,
        collision_rate=res["collision"] / n_episodes,
        timeout_rate=res["timeout"] / n_episodes,
        path_len=float(np.mean(res["len"])),
        steps=float(np.mean(res["steps"])),
        time_s=float(np.mean(res["steps"]) * cfg["dt"]),
        smooth=float(np.mean(res["smooth"])),
        ret=float(np.mean(res["ret"])),
    )
    return out


def convergence_steps(returns, final_frac=0.8, smooth=20):
    """first env-step index (units of episodes) where smoothed return reaches
    final_frac * plateau value."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 50:
        return None
    k = np.ones(smooth) / smooth
    s = np.convolve(r, k, mode="valid")
    plateau = float(np.median(s[-max(1, len(s) // 10):]))
    if plateau <= 0:
        return None
    th = final_frac * plateau
    idx = np.where(s >= th)[0]
    return int(idx[0]) if len(idx) else None
