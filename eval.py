import argparse
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pygame
import torch as th
from helicopter_env import HelicopterEnv
from quantum_policy import QuantumActorCriticPolicy  # noqa: F401 - needed when loading quantum PPO checkpoints
from stable_baselines3 import PPO


class VideoWriter:
    def __init__(self, out_path: str | None = None, fps=60):
        self.fps = fps
        self.out_path = out_path
        self.video_proc = None

    def _start(self, frame):
        if self.out_path and frame is not None and self.video_proc is None:
            height, width = frame.shape[:2]
            ffmpeg_cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{self.fps}",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-crf",
                "1",
                "-pix_fmt",
                "yuv420p",
                self.out_path,
            ]
            self.video_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        if self.out_path and frame is not None:
            self._start(frame)
            if self.video_proc and self.video_proc.stdin:
                self.video_proc.stdin.write(frame.tobytes())

    def close(self):
        if self.video_proc and self.video_proc.stdin:
            self.video_proc.stdin.close()
        if self.video_proc:
            self.video_proc.wait()
            self.video_proc = None


def _done_reason(env):
    game = env.game
    if game.helicopter_pos_y < 0:
        return "flew above the screen"
    if game.helicopter_pos_y > game.HEIGHT:
        return "fell below the screen"
    if game.game_over:
        return "collided with the tunnel"
    return "step limit reached"


def _handle_pygame_events():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return True
    return False


def _hold_final_frame(env, seconds):
    end_time = time.time() + seconds
    while time.time() < end_time:
        if _handle_pygame_events():
            break
        env.render()
        time.sleep(1 / env.metadata["render_fps"])


def eval_agent(
    out_video=None,
    model_path=None,
    n_steps=3000,
    episodes=1,
    hold_on_done=3.0,
    step_delay=0.0,
    fps=60,
    log_every=100,
    deterministic=True,
    seed=None,
    render=True,
):
    if seed is not None:
        np.random.seed(seed)
        th.manual_seed(seed)
    seed_rng = random.Random(seed) if seed is not None else random.SystemRandom()

    render_mode = "human" if render and not out_video else "rgb_array"
    env = HelicopterEnv(render_mode=render_mode)
    model = PPO.load(model_path, env=env)

    video_writer = VideoWriter(out_video) if out_video else None
    clock = pygame.time.Clock() if render and not video_writer else None
    episode_lengths = []
    episode_rewards = []

    stopped_by_user = False
    for episode in range(episodes):
        episode_seed = seed_rng.randrange(0, 2**31 - 1)
        print(f"Episode {episode + 1}/{episodes}, seed={episode_seed}")
        reset_result = env.reset(seed=episode_seed)
        obs, _ = reset_result
        total_reward = 0.0

        for step in range(n_steps):
            if render and not video_writer and _handle_pygame_events():
                print("Evaluation stopped by user.")
                stopped_by_user = True
                break

            action, _ = model.predict(obs, deterministic=deterministic)
            step_result = env.step(action)
            obs, reward, terminated, truncated, info = step_result
            truncated = False
            total_reward += reward

            if log_every and ((step + 1) % log_every == 0 or terminated or truncated):
                print(
                    f"Step {step + 1}: action={int(action)}, "
                    f"reward={reward}, done={terminated or truncated}"
                )

            if video_writer:
                frame = env.render()
                if terminated:
                    for _ in range(10):
                        env.step(action)
                        frame = env.render()
                        video_writer.write(frame)
                else:
                    video_writer.write(frame)

            elif render:
                env.render()
                if clock:
                    clock.tick(fps)

            if step_delay > 0:
                time.sleep(step_delay)

            if terminated or truncated:
                episode_lengths.append(step + 1)
                episode_rewards.append(total_reward)
                print(
                    "Episode ended:",
                    _done_reason(env),
                    "steps=",
                    step + 1,
                    "total_reward=",
                    total_reward,
                )
                if render and not video_writer and hold_on_done > 0:
                    _hold_final_frame(env, hold_on_done)
                break
        else:
            episode_lengths.append(n_steps)
            episode_rewards.append(total_reward)
            print(
                "Episode ended:",
                _done_reason(env),
                "after",
                n_steps,
                "steps",
                "total_reward=",
                total_reward,
            )
            if render and not video_writer and hold_on_done > 0:
                _hold_final_frame(env, hold_on_done)

        if stopped_by_user:
            break

    if episode_lengths:
        print(
            "Evaluation summary:",
            f"episodes={len(episode_lengths)}",
            f"mean_steps={np.mean(episode_lengths):.1f}",
            f"mean_reward={np.mean(episode_rewards):.1f}",
        )

    if video_writer:
        video_writer.close()

    env.close()


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-video", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--n-steps", type=int, default=3000)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--hold-on-done", type=float, default=3.0)
    parser.add_argument("--step-delay", type=float, default=0.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    model = args.model
    if model is None:
        default_model = Path("models") / "quantum_ppo_best.zip"
        if default_model.exists():
            model = str(default_model)
        else:
            log_dir = Path("tmp")
            model_files = sorted(log_dir.glob("*.zip")) if log_dir.exists() else []
            if not model_files:
                raise FileNotFoundError("No model checkpoint found; specify --model.")
            model = str(model_files[-1])

    eval_agent(
        out_video=args.out_video,
        model_path=model,
        n_steps=args.n_steps,
        episodes=args.episodes,
        hold_on_done=args.hold_on_done,
        step_delay=args.step_delay,
        fps=args.fps,
        log_every=args.log_every,
        deterministic=not args.stochastic,
        seed=args.seed,
        render=not args.no_render,
    )


if __name__ == "__main__":
    _main()
