# Helicopter RL with Hybrid Quantum PPO

本项目基于 Pygame 实现了一个复古直升机飞行游戏，并将其封装为 Gymnasium 环境，用于强化学习控制实验。项目支持普通 PPO 训练，以及一种混合量子 PPO 方法：保留 PPO 的训练流程，将 actor 分支替换为可微分模拟的变分量子线路，critic 分支仍使用经典神经网络。

![Gameplay GIF](docs/images/gameplay.gif)

## Features

- Pygame 直升机飞行游戏，支持手动游玩。
- Gymnasium 兼容环境，观测包含直升机状态和前方隧道信息。
- Stable-Baselines3 普通 PPO 训练入口。
- Hybrid Quantum PPO 训练入口，采用量子 actor 与经典 critic。
- 随机隧道地图训练与多局随机评估。
- TensorBoard 训练指标记录。
- 提供预训练模型 `models/quantum_ppo_best.zip`，用于快速评估。

## Installation

推荐使用 Python 3.11 或更高版本。

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

FFmpeg 仅用于 `--out-video` 视频导出，训练和实时评估不需要安装。

## Quick Start

手动运行游戏：

```powershell
.\.venv\Scripts\python.exe helicopter_game.py
```

控制方式：按住 `Space` 上升，松开下降；撞毁后按 `R` 或 `Space` 重新开始，按 `Esc` 退出。

使用预训练量子 PPO 模型进行实时评估：

```powershell
.\.venv\Scripts\python.exe eval.py --n-steps 10000 --hold-on-done 8 --log-every 0
```

显式指定模型：

```powershell
.\.venv\Scripts\python.exe eval.py --model .\models\quantum_ppo_best.zip --n-steps 10000 --hold-on-done 8 --log-every 0
```

多局随机评估，无渲染窗口，仅输出统计结果：

```powershell
.\.venv\Scripts\python.exe eval.py --model .\models\quantum_ppo_best.zip --episodes 20 --n-steps 10000 --hold-on-done 0 --log-every 0 --no-render
```

固定随机种子以复现实验：

```powershell
.\.venv\Scripts\python.exe eval.py --model .\models\quantum_ppo_best.zip --seed 123 --n-steps 10000 --hold-on-done 8 --log-every 0
```

## Training

普通 PPO：

```powershell
.\.venv\Scripts\python.exe train.py --n-envs 8 --total-timesteps 500000 --save-freq 10000
```

输出目录：`tmp/`

Hybrid Quantum PPO：

```powershell
.\.venv\Scripts\python.exe train_quantum_ppo.py --n-envs 8 --total-timesteps 1000000 --save-freq 50000 --eval-freq 50000 --n-eval-episodes 10 --log-dir tmp_quantum
```

输出目录：`tmp_quantum/`

其中：

- `best_model.zip`：评估表现最好的模型。
- `quantum_ppo_final.zip`：训练结束时保存的最终模型。
- `tensorboard/`：TensorBoard 日志。

从已有模型继续训练：

```powershell
.\.venv\Scripts\python.exe train_quantum_ppo.py --model .\models\quantum_ppo_best.zip --n-envs 8 --total-timesteps 500000 --save-freq 50000 --eval-freq 50000 --n-eval-episodes 10 --learning-rate 0.0001 --log-dir tmp_quantum_continue
```

启动 TensorBoard：

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir .\tmp_quantum\tensorboard --port 6007 --host 127.0.0.1
```

然后打开：

```text
http://127.0.0.1:6007/
```

## Method

普通 PPO 使用 Stable-Baselines3 的 `MlpPolicy`。Hybrid Quantum PPO 保留 PPO 的采样、优势估计和 clipped objective，仅替换 actor 表示：

```text
observation -> classical encoder -> variational quantum circuit -> action logits
```

critic 仍为经典 MLP，用于提高训练稳定性。本项目不声称取得量子优势，目标是展示参数化量子线路如何作为策略网络的一部分嵌入经典强化学习流程。

## Project Structure

```text
assets/                  game sprites and font
docs/images/             README media
models/                  pretrained evaluation model
colab_demo.ipynb         quantum-action Q-learning notebook
helicopter_game.py       Pygame game implementation
helicopter_env.py        Gymnasium environment wrapper
train.py                 standard PPO training entry point
quantum_policy.py        hybrid quantum actor-critic policy
train_quantum_ppo.py     hybrid quantum PPO training entry point
eval.py                  model evaluation and visualization
requirements.txt         Python dependencies
```
