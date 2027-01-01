"""三维（PyBullet）实验单元运行器。

与 exp/run_final.py 是同一套实验矩阵与同一套 JSON 输出口径，区别只在环境实现：

    --engine pybullet   三维刚体物理仿真（论文主实验用这个）
    --engine numpy2d    原来的二维运动学环境（用于对照与流程自检）

用法示例（详见 README_三维复现手册.md）：
    python run3d.py --method ppo_proposed --scenario S1 --seed 0 --steps 100000 \
        --out results/final/ppo_proposed_S1_s0.json --save-model models/ppo_proposed_S1_s0.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time

# 必须在 import numpy 之前设置：MKL 2026 的多线程层在部分 Windows 环境下会让进程以
# 0xC06D007F（procedure not found）原生崩溃（本机实测）。本实验的并行度在进程级，
# 不需要 BLAS 多线程；强制顺序层即可，对速度几乎无影响。
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.join(os.path.dirname(_HERE), "exp")
for _p in (_HERE, _EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aoa_lib as L                                   # noqa: E402
from aoa_lib import APF, DQN, DQN_ACTIONS, PPO, convergence_steps   # noqa: E402
from pb_env import DEFAULT_URDF, make_env             # noqa: E402

ENV_CFG = dict(n_beams=24, max_steps=400)
# 奖励权重预设（论文 3.2 节的六项复合奖励；tuned/clearance 用于“90% 指标攻坚”实验）
REWARD_PRESETS = {
    "default":   dict(progress=10.0, goal=60.0, collision=-25.0, step=-0.05,
                      smooth=0.02, deviate=0.05),
    "tuned":     dict(progress=20.0, goal=80.0, collision=-40.0, step=-0.02,
                      smooth=0.02, deviate=0.05),
    "clearance": dict(progress=20.0, goal=80.0, collision=-40.0, step=-0.02,
                      smooth=0.02, deviate=0.05, clearance=2.0, clearance_dist=0.6),
}
COMPOSITE = dict(REWARD_PRESETS["default"])
SPARSE = dict(progress=0.0, goal=60.0, collision=-25.0, step=-0.05, smooth=0.0, deviate=0.0)
L.REWARDS["composite"] = COMPOSITE
L.REWARDS["sparse"] = SPARSE
ODIM = ENV_CFG["n_beams"] + 5
T = 64
N_ENVS = 32

METHODS = {
    "ppo_proposed":      dict(algo="ppo", reward="composite", hidden=(64, 64), norm=True,  anneal=True),
    "ppo_ablate_reward": dict(algo="ppo", reward="sparse",    hidden=(64, 64), norm=True,  anneal=True),
    "ppo_ablate_net":    dict(algo="ppo", reward="composite", hidden=(32,),     norm=False, anneal=False),
    "dqn":               dict(algo="dqn", reward="composite"),
    "apf":               dict(algo="apf", reward="composite"),
}

ENGINE = "pybullet"
DRIVE = "joint"
GUI = False
URDF = DEFAULT_URDF


def new_env(n_envs, scenario, reward, seed, cfg):
    """按 --engine 选择二维/三维环境。"""
    if ENGINE == "numpy2d":
        return make_env(n_envs, scenario, reward, seed, cfg, engine="numpy2d")
    return make_env(n_envs, scenario, reward, seed, cfg, engine="pybullet",
                    gui=GUI, drive=DRIVE, urdf=URDF)


def make_agent(spec, seed):
    if spec["algo"] == "ppo":
        return PPO(obs_dim=ODIM, hidden=spec["hidden"], lr=3e-4, seed=seed,
                   ent=float(spec.get("ent", 0.003)),
                   obs_norm=spec["norm"], adv_norm=spec["norm"], lr_anneal=spec["anneal"])
    if spec["algo"] == "dqn":
        return DQN(obs_dim=ODIM, hidden=(64, 64), lr=1e-3, seed=seed, eps_decay_steps=20_000)
    return None


def evaluate_env(act_fn, scenario, reward, n_episodes=300, seed=12345, n_envs=32):
    """与 aoa_lib.evaluate 完全一致的统计口径，但环境由 new_env 生成。"""
    cfg = dict(L.ENV_CFG)
    cfg.update(ENV_CFG)
    env = new_env(min(n_envs, n_episodes), scenario, reward, seed, cfg)
    res = dict(success=0, collision=0, timeout=0, ret=[], len=[], steps=[], smooth=[])
    done_eps = 0
    try:
        while done_eps < n_episodes:
            a = act_fn(env)
            _, _, _, info = env.step(a)
            k = len(info["idx"])
            if k:
                # 只统计到目标回合数为止：最后一步可能有多个回合同时结束，
                # 若全部计入会让分子超过 n_episodes（三率之和 > 1）。
                take = min(k, n_episodes - done_eps)
                # 每个回合计入且只计入一类（成功 > 碰撞 > 超时），避免同一步既到达又碰撞时重复计数
                for ok_s, ok_c in zip(info["success"][:take], info["collision"][:take]):
                    if ok_s:
                        res["success"] += 1
                    elif ok_c:
                        res["collision"] += 1
                    else:
                        res["timeout"] += 1
                res["ret"] += info["ret"][:take]
                res["len"] += info["len"][:take]
                res["steps"] += info["steps"][:take]
                res["smooth"] += info["smooth"][:take]
                done_eps += take
    finally:
        env.close()
    return dict(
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


def train_ppo(agent, scenario, reward, seed, steps, eval_eps):
    env = new_env(N_ENVS, scenario, reward, seed, ENV_CFG)
    obs = env.obs()
    n_updates = max(1, steps // (N_ENVS * T))
    hist_steps, hist_ret = [], []
    curve, curve_every = [], max(1, n_updates // 12)
    log_every = max(1, n_updates // 10)
    print(f"[train] PPO {scenario}/{reward} 预算 {steps} 环境步 = {n_updates} 次参数更新", flush=True)
    t0 = time.perf_counter()
    try:
        for u in range(n_updates):
            O = np.zeros((T, N_ENVS, ODIM)); A = np.zeros((T, N_ENVS, 2)); LP = np.zeros((T, N_ENVS))
            V = np.zeros((T, N_ENVS)); R = np.zeros((T, N_ENVS)); D = np.zeros((T, N_ENVS))
            for t in range(T):
                a, lp, v = agent.act(obs, update_norm=True)
                nobs, r, d, info = env.step(a)
                O[t], A[t], LP[t], V[t], R[t], D[t] = obs, a, lp, v, r, d
                if info["idx"].size:
                    hist_ret += info["ret"]
                    hist_steps += [(u * T + t + 1) * N_ENVS] * len(info["ret"])
                obs = nobs
            _, _, last_v = agent.act(obs, deterministic=True, update_norm=True)
            adv = np.zeros((T, N_ENVS)); lg = np.zeros(N_ENVS)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else V[t + 1]
                nt = 1.0 - D[t]
                delta = R[t] + 0.99 * nv * nt - V[t]
                lg = delta + 0.99 * 0.95 * nt * lg
                adv[t] = lg
            if agent.cfg.get("lr_anneal", True):
                agent.p_opt.lr = 3e-4 * max(0.1, 1 - u / n_updates)
                agent.v_opt.lr = agent.p_opt.lr
            agent.update(O.reshape(-1, ODIM), A.reshape(-1, 2), LP.reshape(-1),
                         adv.reshape(-1), (adv + V).reshape(-1))
            if (u + 1) % curve_every == 0 or u == n_updates - 1:
                ev = evaluate_env(lambda e: agent.act(e.obs(), deterministic=True)[0],
                                  scenario, reward, n_episodes=50, seed=9000 + u)
                curve.append(dict(step=(u + 1) * N_ENVS * T, success=ev["success_rate"],
                                  ret=ev["ret"]))
            if (u + 1) % log_every == 0 or u == n_updates - 1:
                done_steps = (u + 1) * N_ENVS * T
                el = time.perf_counter() - t0
                print(f"[train] 进度 {done_steps}/{n_updates * N_ENVS * T} 环境步 "
                      f"({100.0 * done_steps / (n_updates * N_ENVS * T):4.0f}%)  "
                      f"已用 {el:5.1f}s  预计还需 {el / done_steps * (n_updates * N_ENVS * T - done_steps):5.1f}s",
                      flush=True)
    finally:
        env.close()
    train_time = time.perf_counter() - t0
    return agent, dict(env_steps=n_updates * N_ENVS * T, train_time_s=train_time,
                       hist_steps=hist_steps, hist_ret=hist_ret, curve=curve)


def train_dqn(agent, scenario, reward, seed, steps, eval_eps):
    n_envs = 8
    env = new_env(n_envs, scenario, reward, seed, ENV_CFG)
    obs = env.obs()
    hist_steps, hist_ret = [], []
    curve, curve_every = [], max(1, steps // 12)
    log_every = max(1, steps // 10)
    print(f"[train] DQN {scenario}/{reward} 预算 {steps} 外层步 × {n_envs} 环境", flush=True)
    t0 = time.perf_counter()
    try:
        for step in range(steps):
            x = agent._prep(obs, update_norm=True)
            a = agent.act(obs, update_norm=True)
            idx = ((a[:, None, :] == DQN_ACTIONS[None, :, :]).all(axis=2)).argmax(axis=1)
            nobs, r, d, info = env.step(a)
            nxt = agent._prep(nobs, update_norm=True)
            for i in range(n_envs):
                agent.store(x[i], int(idx[i]), float(r[i]), nxt[i], float(d[i]))
                agent.learn()
            if info["idx"].size:
                hist_ret += info["ret"]
                hist_steps += [(step + 1) * n_envs] * len(info["ret"])
            obs = nobs
            if (step + 1) % curve_every == 0 or step == steps - 1:
                ev = evaluate_env(lambda e: agent.act(e.obs(), deterministic=True),
                                  scenario, reward, n_episodes=50, seed=9000 + step)
                curve.append(dict(step=(step + 1) * n_envs, success=ev["success_rate"],
                                  ret=ev["ret"], epsilon=agent.epsilon))
            if (step + 1) % log_every == 0 or step == steps - 1:
                el = time.perf_counter() - t0
                print(f"[train] 进度 {step + 1}/{steps} 外层步 "
                      f"({100.0 * (step + 1) / steps:4.0f}%)  已用 {el:5.1f}s  "
                      f"预计还需 {el / (step + 1) * (steps - step - 1):5.1f}s", flush=True)
    finally:
        env.close()
    train_time = time.perf_counter() - t0
    return agent, dict(env_steps=steps * n_envs, train_time_s=train_time,
                       hist_steps=hist_steps, hist_ret=hist_ret, curve=curve)


def pybullet_version():
    if ENGINE == "numpy2d":
        return None
    try:
        import pybullet as p
        return getattr(p, "getAPIVersion", lambda: "unknown")()
    except Exception:
        return "fake-stub"


def main():
    global ENGINE, DRIVE, GUI, URDF, ENV_CFG, COMPOSITE, ODIM
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--scenario", required=True, choices=["S1", "S2", "S3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=500000)
    ap.add_argument("--eval-eps", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="pybullet", choices=["pybullet", "numpy2d"])
    ap.add_argument("--drive", default="joint", choices=["joint", "base"])
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--save-model", default=None, help="把训练好的策略保存为 pkl（供截图脚本用）")
    ap.add_argument("--preset", default="default", choices=list(REWARD_PRESETS),
                    help="奖励权重预设：default=论文默认；tuned/clearance 用于指标攻坚实验")
    ap.add_argument("--max-steps", type=int, default=None, help="单回合步数上限（默认 400）")
    ap.add_argument("--beams", type=int, default=None,
                    help="激光雷达线数（默认 24；48 可提高角分辨率，观测维度同步变为 beams+5）")
    ap.add_argument("--goal-r", type=float, default=None, help="到达判定阈值 / m（默认 0.30）")
    ap.add_argument("--goal-min-dist", type=float, default=None,
                    help="起终点最小距离 / m（默认 5.0；调小会降低场景难度）")
    ap.add_argument("--hidden", default=None, help="PPO 隐藏层，如 128,128")
    ap.add_argument("--scenario-k", type=int, default=None,
                    help="覆盖场景障碍数量（默认取 SCENARIOS，S2=10）")
    ap.add_argument("--scenario-rmin", type=float, default=None, help="覆盖障碍最小半径 / m")
    ap.add_argument("--scenario-rmax", type=float, default=None, help="覆盖障碍最大半径 / m")
    ap.add_argument("--ent", type=float, default=None, help="熵系数（默认 0.003）")
    args = ap.parse_args()

    ENGINE, DRIVE, GUI, URDF = args.engine, args.drive, args.gui, args.urdf

    # ---- 协议与奖励预设（写进 JSON，便于事后核对）----
    ENV_CFG = dict(n_beams=int(args.beams or 24), max_steps=int(args.max_steps or 400))
    if args.beams:
        ODIM = int(args.beams) + 5          # 观测维度 = 雷达线数 + 5（目标 3 + 上一动作 2）
    if args.goal_r is not None:
        ENV_CFG["goal_r"] = float(args.goal_r)
    if args.goal_min_dist is not None:
        ENV_CFG["goal_min_dist"] = float(args.goal_min_dist)
    # 场景难度覆盖（可选）：障碍数量、半径范围
    if args.scenario_k is not None:
        ENV_CFG["k"] = int(args.scenario_k)
    if args.scenario_rmin is not None:
        ENV_CFG["rmin"] = float(args.scenario_rmin)
    if args.scenario_rmax is not None:
        ENV_CFG["rmax"] = float(args.scenario_rmax)
    COMPOSITE = dict(REWARD_PRESETS[args.preset])
    L.REWARDS["composite"] = dict(COMPOSITE)
    if args.hidden:
        hidden = tuple(int(x) for x in str(args.hidden).split(",") if x.strip())
        # 奖励消融（A）必须与主方法同网络，否则消融结论会混杂“网络”变量；
        # 网络消融（B）的定义就是“基础简化网络”，保持其原有 32 单层不动。
        METHODS["ppo_proposed"]["hidden"] = hidden
        METHODS["ppo_ablate_reward"]["hidden"] = hidden
    if args.ent is not None:
        for k in ("ppo_proposed", "ppo_ablate_reward"):
            METHODS[k]["ent"] = float(args.ent)

    spec = METHODS[args.method]
    reward = spec["reward"]
    t_all = time.perf_counter()
    out = dict(method=args.method, scenario=args.scenario, seed=args.seed,
               reward=reward, env_cfg=ENV_CFG, engine=args.engine, drive=args.drive,
               urdf=os.path.abspath(args.urdf) if args.engine == "pybullet" else None,
               pybullet=pybullet_version(),
               preset=args.preset, hidden=list(spec.get("hidden") or []),
               ent=spec.get("ent", 0.003),
               reward_weights=COMPOSITE if reward == "composite" else SPARSE,
               requested_steps=args.steps, eval_eps=args.eval_eps)

    if spec["algo"] == "apf":
        ctrl = APF()
        t0 = time.perf_counter()
        evd = evaluate_env(lambda e, c=ctrl: c.act(e), args.scenario, reward,
                           n_episodes=args.eval_eps, seed=12345)
        train = dict(env_steps=0, train_time_s=0.0, hist_steps=[], hist_ret=[], curve=[])
        eval_time = time.perf_counter() - t0
        evs = evd
    else:
        agent = make_agent(spec, args.seed)
        res = train_ppo(agent, args.scenario, reward, args.seed, args.steps, args.eval_eps) \
            if spec["algo"] == "ppo" else \
            train_dqn(agent, args.scenario, reward, args.seed, args.steps, args.eval_eps)
        agent, train = res
        t0 = time.perf_counter()
        if spec["algo"] == "ppo":
            det_fn = lambda e: agent.act(e.obs(), deterministic=True)[0]
            sto_fn = lambda e: agent.act(e.obs())[0]
        else:
            det_fn = lambda e: agent.act(e.obs(), deterministic=True)
            sto_fn = lambda e: agent.act(e.obs())
        evd = evaluate_env(det_fn, args.scenario, reward, n_episodes=args.eval_eps, seed=12345)
        evs = evaluate_env(sto_fn, args.scenario, reward, n_episodes=args.eval_eps, seed=12345)
        eval_time = time.perf_counter() - t0
        if args.save_model:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_model)), exist_ok=True)
            with open(args.save_model, "wb") as f:
                pickle.dump(dict(agent=agent, method=args.method, scenario=args.scenario,
                                 seed=args.seed, obs_dim=ODIM, hidden=spec.get("hidden")), f)

    hist_ret = np.asarray(train["hist_ret"], dtype=float) if train["hist_ret"] else np.zeros(1)
    k = max(1, len(hist_ret) // 300)
    out.update(
        env_steps=train["env_steps"],
        train_time_s=train["train_time_s"],
        eval_time_s=eval_time,
        wall_time_s=time.perf_counter() - t_all,
        throughput_steps_per_s=(train["env_steps"] / train["train_time_s"]) if train["train_time_s"] > 0 else None,
        eval_deterministic=evd,
        eval_stochastic=evs,
        convergence_episodes=convergence_steps(train["hist_ret"]) if train["hist_ret"] else None,
        train_ret_first50=float(np.mean(hist_ret[:50])),
        train_ret_last50=float(np.mean(hist_ret[-50:])),
        curve=train["curve"],
        hist_steps=train["hist_steps"][::k],
        hist_ret=[round(float(x), 3) for x in hist_ret[::k]],
        python=platform.python_version(), cpu_count=os.cpu_count(),
        host_threads=os.environ.get("OMP_NUM_THREADS", "default"),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[done] {args.method}/{args.scenario}/s{args.seed} engine={args.engine} "
          f"wall={out['wall_time_s']:.1f}s train={out['train_time_s']:.1f}s "
          f"succ_det={evd['success_rate']:.3f} coll={evd['collision_rate']:.3f} "
          f"steps/s={out['throughput_steps_per_s']}")


if __name__ == "__main__":
    main()
