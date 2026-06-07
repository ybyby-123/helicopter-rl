import argparse
import os

from helicopter_env import HelicopterEnv
from quantum_policy import QuantumActorCriticPolicy
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecMonitor


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=500_000,
        help="Number of timesteps to train for",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=10_000,
        help="Approximate checkpoint frequency in environment timesteps",
    )
    parser.add_argument("--log-dir", type=str, default="tmp_quantum")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-qubits", type=int, default=4)
    parser.add_argument("--n-quantum-layers", type=int, default=2)
    parser.add_argument("--actor-hidden-dim", type=int, default=32)
    parser.add_argument(
        "--model",
        type=str,
        help="Existing quantum PPO checkpoint to continue training from",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=50_000,
        help="Approximate frequency in environment timesteps for best-model evaluation",
    )
    parser.add_argument("--n-eval-episodes", type=int, default=5)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)

    vec_env = make_vec_env(
        HelicopterEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={"render_mode": "rgb_array"},
    )
    vec_env = VecMonitor(vec_env, args.log_dir)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.save_freq // max(args.n_envs, 1), 1),
        save_path=args.log_dir,
        name_prefix="quantum_ppo_model",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    callbacks = [checkpoint_callback]

    if not args.no_eval:
        eval_env = make_vec_env(
            HelicopterEnv,
            n_envs=1,
            seed=args.seed + 10_000,
            env_kwargs={"render_mode": "rgb_array"},
        )
        eval_env = VecMonitor(eval_env, os.path.join(args.log_dir, "eval_monitor"))
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=args.log_dir,
                log_path=args.log_dir,
                eval_freq=max(args.eval_freq // max(args.n_envs, 1), 1),
                n_eval_episodes=args.n_eval_episodes,
                deterministic=True,
                render=False,
            )
        )

    if args.model:
        model = PPO.load(
            args.model,
            env=vec_env,
            verbose=1,
            tensorboard_log=os.path.join(args.log_dir, "tensorboard"),
            device="cpu",
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
        )
    else:
        policy_kwargs = dict(
            n_qubits=args.n_qubits,
            n_quantum_layers=args.n_quantum_layers,
            actor_hidden_dim=args.actor_hidden_dim,
            critic_net_arch=(64, 64),
        )

        model = PPO(
            QuantumActorCriticPolicy,
            vec_env,
            verbose=1,
            tensorboard_log=os.path.join(args.log_dir, "tensorboard"),
            device="cpu",
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
        )

    tb_log_name = (
        f"quantum_ppo_nenv{args.n_envs}"
        f"_q{args.n_qubits}"
        f"_l{args.n_quantum_layers}"
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=CallbackList(callbacks),
        tb_log_name=tb_log_name,
        reset_num_timesteps=args.model is None,
    )
    model.save(os.path.join(args.log_dir, "quantum_ppo_final"))


if __name__ == "__main__":
    _main()
