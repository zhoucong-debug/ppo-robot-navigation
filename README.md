# PPO 移动机器人避障

在 PyBullet 中模拟差分轮机器人。策略根据 24 线激光测距、相对目标和上一时刻动作构成的 29 维观测，连续输出线速度与角速度。

![机器人避障演示](docs/demo.gif)

## macOS 快速运行

推荐使用带 Tk 支持的 Python 3.11。在仓库根目录创建虚拟环境并启动可视化演示。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python exp3d/mac_demo.py
```

也可以在安装依赖后运行 ./run-mac.command 。如果缺少 tkinter，可先用下面的无界面命令验证物理仿真。

```bash
python exp3d/demo_show.py --no-gui --scenario S2 --env-seed 2 --quiet
```

## 场景与模型

| 参数 | 场景 | 原实验平均到达率 |
| --- | --- | ---: |
| S1 | 简单静态 | 91.7% |
| S2 | 复杂静态 | 87.2% |
| S3 | 动态障碍 | 64.2% |

原实验按 0.35 m 到达阈值统计，每个场景使用 3 个训练种子，每个模型评估 300 回合。本仓库仅包含种子 0 的三份演示权重。Mac 可视化演示的到达阈值为 0.30 m，单次演示不能复现上表的多种子统计。

[策略实现](exp/aoa_lib.py) · [物理环境](exp3d/pb_env.py) · [训练入口](exp3d/run3d.py)

模型使用 pickle 序列化，请只加载来源可信的文件。
