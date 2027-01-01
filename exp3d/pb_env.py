"""PyBullet 三维物理仿真避障环境（向量化）。

设计目标：**接口与 exp/aoa_lib.py 的 AOAEnv 完全一致**，因此
PPO / DQN / APF / 训练循环 / 评估 / 汇总 / 绘图全部可以原样复用，
二维与三维的差别只在“物理引擎”这一层：

    AOAEnv   : 二维差分轮运动学，解析法射线求交
    PBEnv    : 三维刚体物理（PyBullet），URDF 机器人 + 圆柱障碍 + 围墙，
               关节速度控制驱动左右轮，激光雷达用 rayTestBatch 射线求交

对外接口
    env = PBEnv(n_envs=32, scenario="S1", reward="composite", seed=0, cfg={...})
    env.reset(idx) / env.step(a) -> (obs, reward, done, info) / env.obs() / env.close()
    env.pos, env.th, env.goal, env.obs_p, env.obs_r, env.obs_v     # APF 基线需要

状态（29 维）/ 动作（2 维连续）/ 奖励（复合奖励六项）的定义与二维完全一致，
以保证二维与三维的结果可以直接对照。
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.join(os.path.dirname(_HERE), "exp")
for _p in (_HERE, _EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aoa_lib as L  # noqa: E402  复用 SCENARIOS / REWARDS，保证口径一致

# 与 exp/run_final.py、exp3d/run3d.py 完全相同的奖励权重。
# 用 setdefault 注册，保证单独使用 PBEnv（自检、截图、调试）时不依赖 run3d。
L.REWARDS.setdefault("composite", dict(progress=10.0, goal=60.0, collision=-25.0,
                                       step=-0.05, smooth=0.02, deviate=0.05))
L.REWARDS.setdefault("sparse", dict(progress=0.0, goal=60.0, collision=-25.0,
                                    step=-0.05, smooth=0.0, deviate=0.0))

DEFAULT_URDF = os.path.join(_HERE, "urdf", "diffbot.urdf")

ENV_CFG_3D = dict(
    arena=5.0,               # 场地半边长 / m（围墙位于 ±arena）
    robot_r=0.22,            # 机器人等效半径 / m（与 URDF 外接尺寸一致）
    dt=0.1,                  # 控制周期 / s
    max_steps=400,           # 单回合步数上限
    v_max=0.6,               # 最大线速度 / (m·s^-1)
    w_max=1.6,               # 最大角速度 / (rad·s^-1)
    n_beams=24,              # 激光雷达线数
    lidar_max=3.0,           # 激光量程 / m
    goal_r=0.30,             # 到达判定阈值 / m
    physics_dt=1.0 / 60.0,   # 物理步长 / s（每控制步 6 次物理步进；实测比 1/120 快一倍，
                             # 驱动标定位移 1.175 m 无漂移，见 README 1.7/6 节）
    wheel_radius=0.09,       # 驱动轮半径 / m
    track=0.38,              # 轮距 / m
    wheel_force=25.0,        # 关节电机最大力矩 / N·m
    base_z=0.15,             # 底盘中心离地高度 / m
    beam_z=0.25,             # 激光安装高度 / m（高于底盘与车轮，避免自遮挡）
    obs_height=0.60,         # 障碍圆柱高度 / m
    wall_h=0.60,             # 围墙高度 / m
    cell_gap=5.0,            # 并行环境之间的最小间距 / m
    contact_collision=True,  # 物理接触判定碰撞
    geom_collision=True,     # 几何重叠兜底（与二维判据一致，避免漏判）
    solver_iters=40,
)


def _import_pybullet():
    try:
        import pybullet as p  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "无法导入 pybullet。Windows 上请用 conda-forge 安装（PyPI 没有 Windows 轮子）：\n"
            "  conda create -n ppo3d python=3.11 -y\n"
            "  conda activate ppo3d\n"
            "  conda install -c conda-forge pybullet -y\n"
            "装好后确认解释器正确：python -c \"import pybullet; print(pybullet.getAPIVersion())\"") from exc
    return p


# PyBullet 中不需要 physicsClientId 的纯数学/全局函数（代理时原样透传）
_PURE_FUNCS = {
    "getQuaternionFromEuler", "getEulerFromQuaternion", "getMatrixFromQuaternion",
    "getDifferenceQuaternion", "computeViewMatrix", "computeViewMatrixFromYawPitchRoll",
    "computeProjectionMatrix", "computeProjectionMatrixFOV", "getAPIVersion",
    "setAdditionalSearchPath", "connect", "isConnected", "getConnectionInfo",
    "setRealTimeSimulation", "resetSimulation",
}


class _CidProxy:
    """把 PyBullet 模块包装成“绑定到某个 physicsClientId”的对象。

    PyBullet 允许多个物理客户端共存（每次 connect 产生一个 id），
    但所有带 physicsClientId 参数缺省时都会打到默认客户端，从而在
    “训练环境 + 评估环境同时存在”时互相踩踏。这里统一注入本环境的 cid。
    """

    def __init__(self, module, cid):
        self._m = module
        self._cid = cid

    def __getattr__(self, name):
        attr = getattr(self._m, name)
        if not callable(attr) or name in _PURE_FUNCS:
            return attr

        def call(*a, **kw):
            kw.setdefault("physicsClientId", self._cid)
            return attr(*a, **kw)

        return call


class PBEnv:
    """PyBullet 三维向量化避障环境。"""

    def __init__(self, n_envs=32, scenario="S1", reward="composite", seed=0, cfg=None,
                 urdf=None, gui=False, drive="joint"):
        p_raw = _import_pybullet()
        self._raw = p_raw

        self.cfg = dict(ENV_CFG_3D if cfg is None else {**ENV_CFG_3D, **cfg})
        # 场景参数默认取自 exp/aoa_lib.SCENARIOS，但允许用 cfg 覆盖（k/rmin/rmax/n_dyn），
        # 便于做“场景难度”实验；覆盖值会写进每个实验单元的 JSON（env_cfg），可追溯。
        self.sc = dict(L.SCENARIOS[scenario])
        for _key in ("k", "rmin", "rmax", "n_dyn"):
            if _key in self.cfg:
                self.sc[_key] = self.cfg[_key]
        self.rw = L.REWARDS[reward]
        self.scenario = scenario
        self.reward_name = reward
        self.n = int(n_envs)
        self.K = int(self.sc["k"])
        self.urdf = os.path.abspath(urdf or DEFAULT_URDF)
        self.gui = bool(gui)
        self.drive = drive
        self.rng = np.random.default_rng(seed)

        cfg = self.cfg
        self.n_sub = max(1, int(round(cfg["dt"] / cfg["physics_dt"])))
        self.beam_ang = np.arange(cfg["n_beams"]) * 2 * np.pi / cfg["n_beams"]
        self.ncol = int(math.ceil(math.sqrt(self.n)))
        self.cell = 2.0 * cfg["arena"] + cfg["cell_gap"]

        # ---- 逻辑状态（与 AOAEnv 同名同义，坐标相对“本格中心”）----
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
        self.v_meas = np.zeros(n)
        self.w_meas = np.zeros(n)
        self.lidar = np.full((n, cfg["n_beams"]), cfg["lidar_max"])

        # ---- 连接与场景 ----
        # 关节电机控制模式常量（不同 PyBullet 版本命名略有差异，做一次兼容解析）
        self.VEL = getattr(p_raw, "VELOCITY_CONTROL",
                           getattr(p_raw, "VELOCITY_CONTROLLER", 1))

        self.cid = p_raw.connect(p_raw.GUI if self.gui else p_raw.DIRECT)
        # 之后所有物理调用都绑定到本环境自己的 physicsClientId
        self.p = _CidProxy(p_raw, self.cid)
        p = self.p
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(cfg["physics_dt"])
        p.setPhysicsEngineParameter(fixedTimeStep=cfg["physics_dt"],
                                    numSolverIterations=int(cfg["solver_iters"]),
                                    numSubSteps=1)
        self._build_world()
        self.reset(np.arange(n))

    # ------------------------------------------------------------------
    # 场景搭建
    # ------------------------------------------------------------------
    def _cell_xy(self, i):
        return (i % self.ncol) * self.cell, (i // self.ncol) * self.cell

    def _cyl_collision(self, radius, height):
        """圆柱碰撞体（部分版本用 height，另一些用 length，做一次兼容）。"""
        p = self.p
        try:
            return p.createCollisionShape(p.GEOM_CYLINDER, radius=float(radius),
                                          height=float(height))
        except TypeError:
            return p.createCollisionShape(p.GEOM_CYLINDER, radius=float(radius),
                                          length=float(height))

    def _cyl_visual(self, radius, height, color):
        """圆柱可视体（PyBullet 的 length/height 命名在不同版本不一致）。"""
        p = self.p
        try:
            return p.createVisualShape(p.GEOM_CYLINDER, radius=float(radius),
                                       length=float(height), rgbaColor=color)
        except TypeError:
            return p.createVisualShape(p.GEOM_CYLINDER, radius=float(radius),
                                       height=float(height), rgbaColor=color)

    def _make_obstacle(self, i, k, radius):
        """按当前回合的障碍半径创建/替换圆柱障碍体（半径每回合随机）。"""
        p, cfg = self.p, self.cfg
        cx, cy = self._cell_xy(i)
        cs = self._cyl_collision(radius, cfg["obs_height"])
        vs = self._cyl_visual(radius, cfg["obs_height"], [0.80, 0.35, 0.10, 1.0])
        body = p.createMultiBody(0, cs, vs, [cx, cy, cfg["obs_height"] / 2.0])
        self.obs_ids[i][k] = body
        self.obs_shapes[i][k] = (cs, vs)

    def _drop_obstacle(self, i, k):
        """删除圆柱障碍体。

        实测（PyBullet 3.25 / build 202010061）：`removeBody` 会连同它的
        collision/visual shape 一起释放，单独调用是安静且有效的；
        而再调用 `removeCollisionShape` 只会打印
        “Don't remove collision shape: it is used / Remove body failed”
        且不起作用；`removeVisualShape` 在该版本根本不存在。
        因此这里只调用 removeBody。
        """
        p = self.p
        body = self.obs_ids[i][k]
        if body is None or body < 0:
            return
        try:
            p.removeBody(body)
        except Exception:
            pass
        self.obs_ids[i][k] = None
        self.obs_shapes[i][k] = (None, None)

    def _build_world(self):
        p, cfg = self.p, self.cfg
        A, t, h = cfg["arena"], 0.10, cfg["wall_h"]
        nrow = int(math.ceil(self.n / self.ncol))
        half_x = (self.ncol * self.cell) / 2.0 + 30.0
        half_y = (nrow * self.cell) / 2.0 + 30.0

        # 地面（一整块平板，不依赖 plane.urdf）
        gshape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_x, half_y, 0.05])
        gvis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_x, half_y, 0.05],
                                   rgbaColor=[0.85, 0.85, 0.85, 1.0])
        self.ground_id = p.createMultiBody(0, gshape, gvis, [0, 0, -0.05])

        # 每格四周围墙
        wcs_x = p.createCollisionShape(p.GEOM_BOX, halfExtents=[t, A + t, h / 2.0])
        wvs_x = p.createVisualShape(p.GEOM_BOX, halfExtents=[t, A + t, h / 2.0],
                                    rgbaColor=[0.35, 0.35, 0.35, 1.0])
        wcs_y = p.createCollisionShape(p.GEOM_BOX, halfExtents=[A + t, t, h / 2.0])
        wvs_y = p.createVisualShape(p.GEOM_BOX, halfExtents=[A + t, t, h / 2.0],
                                    rgbaColor=[0.35, 0.35, 0.35, 1.0])
        self.wall_ids = []
        for i in range(self.n):
            cx, cy = self._cell_xy(i)
            self.wall_ids.append([
                p.createMultiBody(0, wcs_x, wvs_x, [cx + A + t, cy, h / 2.0]),
                p.createMultiBody(0, wcs_x, wvs_x, [cx - A - t, cy, h / 2.0]),
                p.createMultiBody(0, wcs_y, wvs_y, [cx, cy + A + t, h / 2.0]),
                p.createMultiBody(0, wcs_y, wvs_y, [cx, cy - A - t, h / 2.0]),
            ])
        self.wall_id_set = {w for ids in self.wall_ids for w in ids}

        # 目标点标记（只有可视化，无碰撞，激光可穿过）
        # 用 0.55 m 高的绿色立柱（而不是薄圆盘），远处/斜视也能清楚看到目标位置
        self.goal_h = 0.55
        self.goal_z = self.goal_h / 2.0
        goal_vis = self._cyl_visual(cfg["goal_r"] * 0.55, self.goal_h,
                                    [0.10, 0.85, 0.25, 1.0])
        self.goal_ids = []
        for i in range(self.n):
            cx, cy = self._cell_xy(i)
            self.goal_ids.append(p.createMultiBody(0, -1, goal_vis,
                                                   [cx, cy, self.goal_z]))

        # 障碍圆柱（半径每个回合重采样，先占位，reset 时替换）
        self.obs_ids = [[None] * self.K for _ in range(self.n)]
        self.obs_shapes = [[None] * self.K for _ in range(self.n)]
        for i in range(self.n):
            for k in range(self.K):
                self._make_obstacle(i, k, 0.35)

        # 机器人（URDF 三维刚体 + 关节电机）
        self.robot_ids = []
        for i in range(self.n):
            cx, cy = self._cell_xy(i)
            self.robot_ids.append(p.loadURDF(self.urdf,
                                             basePosition=[cx, cy, cfg["base_z"]],
                                             useFixedBase=False))
        self.robot_set = set(self.robot_ids)
        self._robot_index = {rid: i for i, rid in enumerate(self.robot_ids)}

        # 关节索引与摩擦参数
        self.j_left = [None] * self.n
        self.j_right = [None] * self.n
        casters = []
        for i, rid in enumerate(self.robot_ids):
            for j in range(p.getNumJoints(rid)):
                info = p.getJointInfo(rid, j)
                name = info[1].decode() if isinstance(info[1], bytes) else str(info[1])
                if name == "left_wheel_joint":
                    self.j_left[i] = j
                    p.changeDynamics(rid, j, lateralFriction=1.2, spinningFriction=0.02,
                                     rollingFriction=0.0)
                elif name == "right_wheel_joint":
                    self.j_right[i] = j
                    p.changeDynamics(rid, j, lateralFriction=1.2, spinningFriction=0.02,
                                     rollingFriction=0.0)
                elif "caster" in name:
                    casters.append((rid, j))
            if self.j_left[i] is None or self.j_right[i] is None:
                raise RuntimeError(f"URDF 中未找到左右驱动轮关节：{self.urdf}")
        for rid, j in casters:   # 脚轮：零摩擦滑动支撑
            p.changeDynamics(rid, j, lateralFriction=0.0, spinningFriction=0.0,
                             rollingFriction=0.0)
        p.changeDynamics(self.ground_id, -1, lateralFriction=1.0, spinningFriction=0.0,
                         rollingFriction=0.0)

    # ------------------------------------------------------------------
    # 回合初始化（场景采样与 AOAEnv.reset 完全一致）
    # ------------------------------------------------------------------
    def _sample(self, m):
        rng, cfg, sc = self.rng, self.cfg, self.sc
        A = cfg["arena"] - cfg["robot_r"] - 0.1
        p0 = rng.uniform(-A, A, size=(m, 2))
        g = np.zeros_like(p0)
        for _ in range(200):
            g = rng.uniform(-A, A, size=(m, 2))
            far = np.linalg.norm(g - p0, axis=1) > cfg.get("goal_min_dist", 5.0)
            g[~far] = p0[~far] + 99.0
            if far.all():
                break
        op = rng.uniform(-(A - 0.4), A - 0.4, size=(m, self.K, 2))
        orr = rng.uniform(sc["rmin"], sc["rmax"], size=(m, self.K))
        for _ in range(60):
            ok = np.ones(m, dtype=bool)
            d_start = np.linalg.norm(op - p0[:, None, :], axis=2)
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
            nb = int(bad.sum())
            op[bad] = rng.uniform(-(A - 0.4), A - 0.4, size=(nb, self.K, 2))
            orr[bad] = rng.uniform(sc["rmin"], sc["rmax"], size=(nb, self.K))
        ov = np.zeros((m, self.K, 2))
        nd = sc["n_dyn"]
        if nd > 0:
            sp = rng.uniform(0.30, 0.55, size=(m, nd))
            ang = rng.uniform(-np.pi, np.pi, size=(m, nd))
            ov[:, :nd, 0] = sp * np.cos(ang)
            ov[:, :nd, 1] = sp * np.sin(ang)
        return p0, g, op, orr, ov

    def reset(self, idx):
        p, cfg = self.p, self.cfg
        idx = np.asarray(idx, dtype=int).ravel()
        if idx.size == 0:
            return
        st, gl, op, orr, ov = self._sample(len(idx))
        for k, i in enumerate(idx):
            i = int(i)
            cx, cy = self._cell_xy(i)
            th0 = math.atan2(gl[k, 1] - st[k, 1], gl[k, 0] - st[k, 0])
            p.resetBasePositionAndOrientation(
                self.robot_ids[i], [cx + st[k, 0], cy + st[k, 1], cfg["base_z"]],
                p.getQuaternionFromEuler([0.0, 0.0, th0]))
            p.resetBaseVelocity(self.robot_ids[i], [0, 0, 0], [0, 0, 0])
            p.resetJointState(self.robot_ids[i], self.j_left[i], 0.0, 0.0)
            p.resetJointState(self.robot_ids[i], self.j_right[i], 0.0, 0.0)
            for m in range(self.K):
                self._drop_obstacle(i, m)
                self._make_obstacle(i, m, orr[k, m])
                p.resetBasePositionAndOrientation(
                    self.obs_ids[i][m],
                    [cx + op[k, m, 0], cy + op[k, m, 1], cfg["obs_height"] / 2.0],
                    [0, 0, 0, 1])
            p.resetBasePositionAndOrientation(self.goal_ids[i],
                                              [cx + gl[k, 0], cy + gl[k, 1], self.goal_z],
                                              [0, 0, 0, 1])

        self.start[idx] = st
        self.goal[idx] = gl
        self.obs_p[idx] = op
        self.obs_r[idx] = orr
        self.obs_v[idx] = ov
        self.pos[idx] = st
        self.th[idx] = np.arctan2(gl[:, 1] - st[:, 1], gl[:, 0] - st[:, 0])
        self.prev_a[idx] = 0.0
        self.t[idx] = 0
        self.path[idx] = 0.0
        self.ep_ret[idx] = 0.0
        self.ep_len[idx] = 0
        self.smooth_acc[idx] = 0.0
        self.v_meas[idx] = 0.0
        self.w_meas[idx] = 0.0
        self._cast_lidar()

    # ------------------------------------------------------------------
    # 感知：三维射线求交（激光雷达）
    # ------------------------------------------------------------------
    def _cast_lidar(self):
        p, cfg = self.p, self.cfg
        n, B = self.n, cfg["n_beams"]
        ang = self.th[:, None] + self.beam_ang[None, :]
        d = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=-1)   # n,B,3
        off = np.array([self._cell_xy(i) for i in range(n)], dtype=float)
        frm = np.concatenate([self.pos + off, np.full((n, 1), cfg["beam_z"])], axis=1)
        tos = frm[:, None, :] + d * cfg["lidar_max"]                            # n,B,3
        res = p.rayTestBatch(np.repeat(frm, B, axis=0).tolist(),
                             tos.reshape(-1, 3).tolist())
        obj = np.array([r[0] for r in res], dtype=np.int64).reshape(n, B)
        frac = np.array([r[2] for r in res], dtype=float).reshape(n, B)
        dist = np.clip(frac, 0.0, 1.0) * cfg["lidar_max"]
        self_hit = obj == np.array(self.robot_ids, dtype=np.int64)[:, None]
        self.lidar = np.where(self_hit, cfg["lidar_max"], dist)
        return self.lidar

    def obs(self):
        cfg = self.cfg
        lid = self.lidar / cfg["lidar_max"]
        dvec = self.goal - self.pos
        dist = np.linalg.norm(dvec, axis=1)
        bearing = np.arctan2(dvec[:, 1], dvec[:, 0]) - self.th
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        state = np.concatenate([
            lid,
            (dist / (2 * cfg["arena"]))[:, None],
            np.cos(bearing)[:, None], np.sin(bearing)[:, None],
            (self.prev_a[:, 0] / cfg["v_max"])[:, None],
            (self.prev_a[:, 1] / cfg["w_max"])[:, None],
        ], axis=1)
        return state.astype(np.float64)

    # ------------------------------------------------------------------
    # 碰撞：物理接触 ∪ 几何重叠
    # ------------------------------------------------------------------
    def _detect_collision(self):
        p, cfg = self.p, self.cfg
        collide = np.zeros(self.n, dtype=bool)
        if cfg.get("contact_collision", True):
            for c in p.getContactPoints():
                a, b = int(c[1]), int(c[2])
                ia, ib = self._robot_index.get(a), self._robot_index.get(b)
                i = ia if ia is not None else ib
                if i is None:
                    continue
                other = b if ia is not None else a
                if other == self.ground_id:
                    continue
                collide[i] = True
        if cfg.get("geom_collision", True):
            wall = np.abs(self.pos).max(axis=1) > (cfg["arena"] - cfg["robot_r"])
            dd = np.linalg.norm(self.obs_p - self.pos[:, None, :], axis=2)
            hit_obs = (dd < (self.obs_r + cfg["robot_r"])).any(axis=1)
            collide |= wall | hit_obs
        return collide

    # ------------------------------------------------------------------
    # 环境步进
    # ------------------------------------------------------------------
    def step(self, a):
        p, cfg, sc = self.p, self.cfg, self.sc
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        v = (a[:, 0] + 1.0) * 0.5 * cfg["v_max"]
        w = a[:, 1] * cfg["w_max"]

        d_prev = np.linalg.norm(self.goal - self.pos, axis=1)
        pos_prev = self.pos.copy()

        # 动态障碍物（与二维一致：撞墙反弹）
        nd = sc["n_dyn"]
        if nd > 0:
            self.obs_p[:, :nd] += self.obs_v[:, :nd] * cfg["dt"]
            lim = cfg["arena"] - self.obs_r[:, :nd] - 0.05
            hit = np.abs(self.obs_p[:, :nd]) > lim[..., None]
            self.obs_v[:, :nd] = np.where(hit, -self.obs_v[:, :nd], self.obs_v[:, :nd])
            self.obs_p[:, :nd] = np.clip(self.obs_p[:, :nd], -lim[..., None], lim[..., None])
            for i in range(self.n):
                cx, cy = self._cell_xy(i)
                for m in range(nd):
                    p.resetBasePositionAndOrientation(
                        self.obs_ids[i][m],
                        [cx + self.obs_p[i, m, 0], cy + self.obs_p[i, m, 1],
                         cfg["obs_height"] / 2.0], [0, 0, 0, 1])

        # 驱动
        if self.drive == "joint":
            r, tr = cfg["wheel_radius"], cfg["track"]
            wl = (v - w * tr / 2.0) / r
            wr = (v + w * tr / 2.0) / r
            for i in range(self.n):
                p.setJointMotorControlArray(
                    self.robot_ids[i], [self.j_left[i], self.j_right[i]],
                    self.VEL,
                    targetVelocities=[float(wl[i]), float(wr[i])],
                    forces=[cfg["wheel_force"], cfg["wheel_force"]])
        else:  # drive == "base"：直接设定底盘速度，便于排错与对照
            lin = np.stack([v * np.cos(self.th), v * np.sin(self.th),
                            np.zeros(self.n)], axis=1)
            for i in range(self.n):
                p.resetBaseVelocity(self.robot_ids[i], lin[i].tolist(),
                                    [0.0, 0.0, float(w[i])])

        for _ in range(self.n_sub):
            p.stepSimulation()

        self._sync_state()
        self._cast_lidar()
        collide = self._detect_collision()

        self.t += 1
        self.ep_len += 1
        d_now = np.linalg.norm(self.goal - self.pos, axis=1)
        reached = d_now < cfg["goal_r"]
        timeout = self.t >= cfg["max_steps"]
        step_len = np.linalg.norm(self.pos - pos_prev, axis=1)
        self.path += step_len

        rw = self.rw
        prog = d_prev - d_now
        smooth = ((v - self.prev_a[:, 0]) / cfg["v_max"]) ** 2 + \
                 ((w - self.prev_a[:, 1]) / cfg["w_max"]) ** 2
        gv = self.goal - self.start
        gl_ = np.linalg.norm(gv, axis=1) + 1e-9
        lat = np.abs((self.pos - self.start)[:, 0] * gv[:, 1]
                     - (self.pos - self.start)[:, 1] * gv[:, 0]) / gl_
        deviate = np.clip(lat - 0.25, 0.0, 1.0)
        r = (rw["progress"] * prog + rw["step"]
             - rw["smooth"] * smooth - rw["deviate"] * deviate)
        # 可选：近障碍惩罚（clearance>0 时启用），鼓励保持安全间距、减少贴边通行导致的碰撞
        clr_w = rw.get("clearance", 0.0)
        if clr_w:
            near = np.clip(rw.get("clearance_dist", 0.6) - self.lidar.min(axis=1), 0.0, None)
            r = r - clr_w * near
        r = r + np.where(reached, rw["goal"], 0.0) + np.where(collide, rw["collision"], 0.0)

        done = collide | reached | timeout
        self.ep_ret += r
        self.smooth_acc += np.abs(w - self.prev_a[:, 1]) / cfg["w_max"]
        self.prev_a = np.stack([v, w], axis=1)
        self.v_meas = step_len / cfg["dt"]

        finished = np.where(done)[0]
        info = {"success": [], "collision": [], "timeout": [], "ret": [],
                "len": [], "steps": [], "smooth": [], "v_meas": [], "w_meas": [],
                "idx": finished}
        for i in finished:
            info["success"].append(bool(reached[i]))
            info["collision"].append(bool(collide[i]))
            info["timeout"].append(bool(timeout[i] and not reached[i] and not collide[i]))
            info["ret"].append(float(self.ep_ret[i]))
            info["len"].append(float(self.path[i]))
            info["steps"].append(int(self.ep_len[i]))
            info["smooth"].append(float(self.smooth_acc[i] / max(1, self.ep_len[i])))
            info["v_meas"].append(float(self.v_meas[i]))
            info["w_meas"].append(float(self.w_meas[i]))
        info["final_pos"] = self.pos[finished].copy() if len(finished) else np.zeros((0, 2))
        if len(finished):
            self.reset(finished)
        return self.obs(), r, done, info

    def _sync_state(self):
        p = self.p
        for i in range(self.n):
            pos, orn = p.getBasePositionAndOrientation(self.robot_ids[i])
            cx, cy = self._cell_xy(i)
            self.pos[i, 0] = pos[0] - cx
            self.pos[i, 1] = pos[1] - cy
            qx, qy, qz, qw = orn
            self.th[i] = math.atan2(2.0 * (qw * qz + qx * qy),
                                    1.0 - 2.0 * (qy * qy + qz * qz))
            lin, ang = p.getBaseVelocity(self.robot_ids[i])
            self.v_meas[i] = math.hypot(lin[0], lin[1])
            self.w_meas[i] = ang[2]

    def place_obstacles(self, i, xy, radius):
        """把第 i 个环境的障碍物直接摆到指定位置（自检与截图脚本使用）。"""
        p = self.p
        cx, cy = self._cell_xy(i)
        xy = np.asarray(xy, dtype=float).reshape(self.K, 2)
        radius = np.asarray(radius, dtype=float).reshape(self.K)
        for m in range(self.K):
            self._drop_obstacle(i, m)
            self._make_obstacle(i, m, radius[m])
            p.resetBasePositionAndOrientation(
                self.obs_ids[i][m],
                [cx + xy[m, 0], cy + xy[m, 1], self.cfg["obs_height"] / 2.0], [0, 0, 0, 1])
        self.obs_p[i] = xy
        self.obs_r[i] = radius
        self.obs_v[i] = 0.0
        self._cast_lidar()

    def teleport(self, i, xy, yaw, goal=None):
        """把第 i 个机器人直接放到指定位置/朝向（自检与截图脚本使用）。"""
        p = self.p
        cx, cy = self._cell_xy(i)
        p.resetBasePositionAndOrientation(
            self.robot_ids[i], [cx + float(xy[0]), cy + float(xy[1]), self.cfg["base_z"]],
            p.getQuaternionFromEuler([0.0, 0.0, float(yaw)]))
        p.resetBaseVelocity(self.robot_ids[i], [0, 0, 0], [0, 0, 0])
        self.pos[i] = [float(xy[0]), float(xy[1])]
        self.th[i] = float(yaw)
        if goal is not None:
            self.goal[i] = [float(goal[0]), float(goal[1])]
            p.resetBasePositionAndOrientation(self.goal_ids[i],
                                              [cx + float(goal[0]), cy + float(goal[1]),
                                               self.goal_z],
                                              [0, 0, 0, 1])
        self._cast_lidar()

    def close(self):
        try:
            self._raw.disconnect(self.cid)
        except Exception:
            pass


def make_env(n_envs, scenario, reward, seed, cfg=None, engine="pybullet", **kw):
    """统一的二维/三维环境工厂（供 run3d.py --engine 使用）。"""
    if engine == "numpy2d":
        return L.AOAEnv(n_envs, scenario, reward, seed=seed, cfg=cfg)
    return PBEnv(n_envs, scenario, reward, seed=seed, cfg=cfg, **kw)
