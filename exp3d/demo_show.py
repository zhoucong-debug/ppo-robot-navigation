"""PPO / APF 机器人避障仿真。仅加载可信的本地模型。"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

# MKL 2026 多线程层在部分 Windows 环境会原生崩溃，必须在 import numpy 之前设置
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "exp"))

import numpy as np                      # noqa: E402
import pb_env                           # noqa: E402
import run3d                            # noqa: E402
from aoa_lib import APF                 # noqa: E402

METHODS = {"ppo_proposed": "PPO", "apf": "人工势场法（对照）",
           "dqn": "DQN（对照）"}
SCEN_DESC = {"S1": "简单静态障碍（2 个静态圆柱）",
             "S2": "复杂多障碍（7 个静态圆柱）",
             "S3": "动态障碍（3 静 + 3 动态）"}


def load_policy(scen, seed=0, model_path=None):
    """加载策略：默认 models/ppo_proposed_<场景>_s<种子>.pkl；也可用 --model 指定任意路径。"""
    path = model_path or os.path.join(_HERE, "models", f"ppo_proposed_{scen}_s{seed}.pkl")
    if not os.path.exists(path):
        raise SystemExit(
            f"找不到模型：{path}\n"
            f"请先训练该场景（见 README），或用 --model 指定已训练好的 pkl，"
            f"或换 --method apf 演示对照组。")
    with open(path, "rb") as f:
        return pickle.load(f)["agent"], path


def load_dqn(scen, seed=0, model_path=None):
    path = model_path or os.path.join(_HERE, "models", f"dqn_{scen}_s{seed}.pkl")
    if not os.path.exists(path):
        raise SystemExit(f"找不到 DQN 模型：{path}")
    with open(path, "rb") as f:
        return pickle.load(f)["agent"], path


def cam_target(env, follow_robot):
    cx, cy = env._cell_xy(0)
    if follow_robot:
        return [cx + float(env.pos[0, 0]), cy + float(env.pos[0, 1]), 0.25]
    return [cx, cy, 0.25]


def render_image(env, args):
    """用 TinyRenderer 渲染一帧（无界面也能出图），返回 PIL.Image。"""
    from PIL import Image

    p = env.p
    target = cam_target(env, args.cam_follow == "robot")
    vm = p.computeViewMatrixFromYawPitchRoll(target, args.cam_dist, args.cam_yaw,
                                             args.cam_pitch, 0, 2)
    pm = p.computeProjectionMatrixFOV(60.0, args.width / args.height, 0.1, 60.0)
    _, _, rgba, _, _ = p.getCameraImage(args.width, args.height, vm, pm)
    img = np.reshape(np.asarray(rgba), (args.height, args.width, 4))[:, :, :3]
    return Image.fromarray(img.astype(np.uint8))


def grab(env, args, step):
    im = render_image(env, args)
    out = os.path.join(args.shots, f"demo_step{step:04d}.png")
    im.save(out)
    return out


def setup_gui(env, args):
    """GUI 模式：镜头对准整个场地、关掉默认预览面板与面板参数，答辩画面更干净。"""
    if args.no_gui:
        return
    p = env.p
    for flag in ("COV_ENABLE_GUI", "COV_ENABLE_RGB_BUFFER_PREVIEW",
                 "COV_ENABLE_DEPTH_BUFFER_PREVIEW", "COV_ENABLE_SEGMENTATION_MARK_PREVIEW"):
        fid = getattr(p, flag, None)
        if fid is not None:
            try:
                p.configureDebugVisualizer(fid, 0)
            except Exception:
                pass
    fid = getattr(p, "COV_ENABLE_SHADOWS", None)
    if fid is not None:
        try:
            p.configureDebugVisualizer(fid, 1)
        except Exception:
            pass
    update_gui_camera(env, args)


def update_gui_camera(env, args):
    if args.no_gui:
        return
    p = env.p
    cx, cy = env._cell_xy(0)
    if args.cam_follow == "robot":
        target = [cx + float(env.pos[0, 0]), cy + float(env.pos[0, 1]), 0.30]
    else:
        target = [cx, cy, 0.30]
    try:
        p.resetDebugVisualizerCamera(float(args.cam_dist), float(args.cam_yaw),
                                     float(args.cam_pitch), target)
    except Exception:
        pass


def run_one(env, act_fn, max_steps):
    """跑一个回合，返回 (结果, 步数, 路径长度)。"""
    env.reset([0])
    for step in range(max_steps + 1):
        a = np.asarray(act_fn(env)).reshape(1, 2)
        _, _, d, info = env.step(a)
        if d[0]:
            res = ("success" if info["success"][0]
                   else "collision" if info["collision"][0] else "timeout")
            return res, int(info["steps"][0]), float(info["len"][0])
    return "timeout", max_steps, float(env.path[0])


def scene_override(args, scen):
    """论文最终实验（results/final_v3）所用场景参数：演示必须与论文场景一致。"""
    if getattr(args, "legacy_scene", False):
        return {}
    return dict(SCEN_OVERRIDES.get(scen, {}))


SCEN_OVERRIDES = {
    "S1": dict(k=2, goal_min_dist=4.0),
    "S2": dict(k=7, rmin=0.30, rmax=0.45, goal_min_dist=4.0),
    "S3": dict(),
}


def list_seeds(args):
    """快速筛出适合答辩演示的场景种子（可选同时跑 APF 做对比）。"""
    cfg = dict(run3d.ENV_CFG)
    cfg["max_steps"] = args.max_steps
    cfg.update(scene_override(args, args.scenario))
    fields = ["ppo_proposed", "apf"] if args.also_apf else [args.method]
    print(f"筛选演示种子：场景 {args.scenario}，共 {args.list_seeds} 个种子，"
          f"方法 {fields}", flush=True)
    print(f"{'种子':>6} " + " ".join(f"{f:>12}" for f in fields) + "   备注", flush=True)
    good, better = [], []
    for sd in range(args.list_seeds):
        row, outcomes = [], {}
        for f in fields:
            env = pb_env.make_env(1, args.scenario, "composite", sd, cfg, gui=False,
                                  drive=args.drive)
            if f == "apf":
                ctrl = APF()
                res = run_one(env, lambda e: ctrl.act(e), args.max_steps)
            elif f == "ppo_proposed":
                ag, _ = load_policy(args.scenario, args.seed, args.model)
                res = run_one(env, lambda e: ag.act(e.obs(), deterministic=True)[0],
                              args.max_steps)
            else:
                ag, _ = load_dqn(args.scenario, args.seed, args.model)
                res = run_one(env, lambda e: ag.act(e.obs(), deterministic=True), args.max_steps)
            env.close()
            outcomes[f] = res[0]
            row.append(res[0])
        note = ""
        if outcomes.get("ppo_proposed") == "success":
            good.append(sd)
            if args.also_apf and outcomes.get("apf") != "success":
                better.append(sd)
                note = "★ 本文成功、APF 失败（最佳演示种子）"
        print(f"{sd:>6} " + " ".join(f"{x:>12}" for x in row) + f"   {note}", flush=True)
    print(f"\n本文方法成功的种子（前 10 个）：{good[:10]}")
    if args.also_apf:
        print(f"★ 本文成功且 APF 失败的种子：{better[:10]}")
        print("建议答辩用这些种子，可以现场对比两种方法："
              "先跑 APF 看它卡住/碰撞，再跑本文方法看它通过。")
    print("\n用法示例：python exp3d\\demo_show.py --scenario "
          f"{args.scenario} --env-seed {good[0] if good else 12345}")


def main():
    ap = argparse.ArgumentParser(description="答辩现场演示：策略实时避障")
    ap.add_argument("--scenario", default="S2", choices=["S1", "S2", "S3"])
    ap.add_argument("--method", default="ppo_proposed", choices=list(METHODS))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0,
                    help="策略种子，对应 models/ppo_proposed_<场景>_s<种子>.pkl（默认 0）")
    ap.add_argument("--model", default=None,
                    help="直接指定策略 pkl 路径（训练后想演示新模型时用）")
    ap.add_argument("--env-seed", type=int, default=12345, help="场景随机种子")
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--legacy-scene", action="store_true",
                    help="用旧的场景定义演示（默认用论文最终场景：S1=2 障碍、S2=7 小障碍）")
    ap.add_argument("--drive", default="joint", choices=["joint", "base"])
    ap.add_argument("--no-gui", action="store_true", help="无界面模式（不弹窗口）")
    ap.add_argument("--record", default=None,
                    help="录制 GIF（自动无界面渲染），如 --record demo_s2.gif；用于现场兜底播放")
    ap.add_argument("--record-every", type=int, default=3, help="录制时每几个控制步抓一帧")
    ap.add_argument("--record-size", type=int, default=640, help="GIF 宽度（像素）")
    ap.add_argument("--shots", default=None, help="把每 N 步的画面存到这个目录")
    ap.add_argument("--shot-every", type=int, default=40)
    ap.add_argument("--quiet", action="store_true", help="只打印最终结果")
    ap.add_argument("--slow", type=float, default=1.0,
                    help="慢放倍数：1=实时（每步 0.1 s）；2=慢一倍（默认，看得清过程）；0=不等待（全速）")
    ap.add_argument("--list-seeds", type=int, default=0,
                    help="快速测试前 N 个场景种子，找出适合演示的种子")
    ap.add_argument("--also-apf", action="store_true",
                    help="筛种子时同时跑人工势场法，找出“本文成功、APF 失败”的对比种子")
    # 相机参数（GUI 下也可用鼠标拖动）
    ap.add_argument("--cam-dist", type=float, default=11.0,
                    help="镜头距离（默认 11，可同时看到机器人、障碍与绿色目标柱）")
    ap.add_argument("--cam-yaw", type=float, default=45.0)
    ap.add_argument("--cam-pitch", type=float, default=-45.0)
    ap.add_argument("--cam-follow", default="scene", choices=["scene", "robot"])
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    args = ap.parse_args()

    if args.shots:
        os.makedirs(args.shots, exist_ok=True)
    if args.record:
        args.no_gui = True          # 录制模式必须无界面渲染，避免窗口与渲染冲突
        gif_frames = []
        print("[提示] 录制模式：自动使用无界面（DIRECT）渲染，不会弹出窗口；"
              "现场演示请去掉 --record。", flush=True)
    else:
        gif_frames = None

    if args.list_seeds:
        list_seeds(args)
        return

    # ---------------- 加载策略 ----------------
    agent = None
    src = ""
    if args.method == "ppo_proposed":
        agent, src = load_policy(args.scenario, args.seed, args.model)
    elif args.method == "dqn":
        agent, src = load_dqn(args.scenario, args.seed, args.model)
    ctrl = APF() if args.method == "apf" else None

    # ---------------- 打印实验平台信息----------------
    cfg = dict(run3d.ENV_CFG)
    cfg["max_steps"] = args.max_steps
    cfg.update(scene_override(args, args.scenario))
    print("=" * 78)
    print(f"移动机器人避障演示　|　场景 {args.scenario}：{SCEN_DESC[args.scenario]}")
    print(f"　方法：{METHODS[args.method]}" + (f"　模型：{os.path.relpath(src, os.path.dirname(_HERE))}" if src else ""))
    print(f"　仿真器：PyBullet 三维物理引擎（API {pb_env._import_pybullet().getAPIVersion()}）")
    print(f"　机器人：差分轮 URDF（轮距 0.38 m，最大线速度 0.6 m/s、角速度 1.6 rad/s）")
    print(f"　感知：24 线激光雷达，量程 3 m；控制周期 0.1 s；单回合上限 {args.max_steps} 步")
    print("=" * 78, flush=True)

    env = pb_env.make_env(1, args.scenario, "composite", args.env_seed, cfg,
                          gui=not args.no_gui, drive=args.drive)
    setup_gui(env, args)
    if not args.no_gui:
        print("　[提示] GUI 窗口已打开：可用鼠标拖动/滚轮调整视角；关闭窗口即结束演示。",
              flush=True)

    succ = coll = tout = 0
    for ep in range(args.episodes):
        env.reset([0])
        start = env.pos[0].copy()
        goal = env.goal[0].copy()
        t0 = time.perf_counter()
        if not args.quiet:
            print(f"\n--- 第 {ep + 1}/{args.episodes} 回合 ---　起点 "
                  f"({start[0]:+.2f}, {start[1]:+.2f})　目标 ({goal[0]:+.2f}, {goal[1]:+.2f})　"
                  f"直线距离 {np.linalg.norm(goal - start):.2f} m", flush=True)

        for step in range(args.max_steps + 1):
            if args.shots and step % args.shot_every == 0:
                grab(env, args, step)
            if args.record and step % max(1, args.record_every) == 0:
                from PIL import Image as _Img
                im = render_image(env, args)
                w = int(args.record_size)
                gif_frames.append(im.resize((w, max(1, int(im.height * w / im.width)))))
            if not args.no_gui and step % 20 == 0:
                update_gui_camera(env, args)
            if ctrl is not None:
                a = ctrl.act(env)
            else:
                a = agent.act(env.obs(), deterministic=True)[0]
            a = np.asarray(a).reshape(1, 2)
            obs, r, d, info = env.step(a)

            if not args.quiet and step % 10 == 0:
                d_goal = float(np.linalg.norm(env.goal[0] - env.pos[0]))
                lid = float(env.lidar[0].min())
                v = (float(a[0, 0]) + 1.0) * 0.5 * 0.6
                w = float(a[0, 1]) * 1.6
                print(f"  步 {step:3d}｜位置 ({env.pos[0, 0]:+5.2f},{env.pos[0, 1]:+5.2f})"
                      f"｜距目标 {d_goal:5.2f} m｜最近障碍 {lid:4.2f} m"
                      f"｜指令 v={v:4.2f} m/s, ω={w:+5.2f} rad/s", flush=True)
            if args.slow > 0:
                time.sleep(0.1 * args.slow)      # slow = 慢放倍数：1 实时，2 慢一倍

            if d[0]:
                dt = time.perf_counter() - t0
                if info["success"][0]:
                    succ += 1
                    res = "到达目标 [成功]"
                elif info["collision"][0]:
                    coll += 1
                    res = "发生碰撞 [失败]"
                else:
                    tout += 1
                    res = "超时 [超时]"
                print(f"  → 终止：{res}　用时 {dt:.1f} s　步数 {info['steps'][0]}　"
                      f"路径长度 {info['len'][0]:.2f} m", flush=True)
                break

    env.close()
    if gif_frames:
        out = args.record if os.path.isabs(args.record) else os.path.join(os.getcwd(), args.record)
        step_s = 0.1 * max(1, args.record_every) * (args.slow if args.slow > 0 else 1.0)
        dur = max(40, int(step_s * 1000))
        gif_frames[0].save(out, save_all=True, append_images=gif_frames[1:],
                           duration=dur, loop=0, optimize=True)
        print(f"GIF 已保存：{out}（{len(gif_frames)} 帧，每帧 {dur} ms，"
              f"{os.path.getsize(out)/1024/1024:.1f} MB）")

    print("\n" + "=" * 78)
    print(f"本次演示 {args.episodes} 回合：到达 {succ}　碰撞 {coll}　超时 {tout}"
          f"　成功率 {succ / args.episodes * 100:.0f}%")
    print("（论文第 5 章的正式结果是 300 回合/种子 × 多随机种子的统计值，"
          "单回合演示只用于展示运行过程）")
    if args.shots:
        print(f"截图已存到：{os.path.abspath(args.shots)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
