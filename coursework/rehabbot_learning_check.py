"""100k-step learning check with checkpoints; not a completed paper reproduction.

Run from the RehabBot repository using its existing Python environment:
    python coursework/rehabbot_learning_check.py

Calls the original right-arm environment without editing its implementation.
Uses SAC settings read from SAC-1.5M-R-2.5.zip. Evaluations follow the
comparison script's stochastic prediction convention. No new packages needed.
Model checkpoints are kept outside the git repository in ~/rehabbot-checkpoints/.
Only the final model has a matching saved replay buffer for continued training.
"""
import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import importlib.metadata
import inspect
import json
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--eval-every', type=int, default=10000)
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint-every', type=int, default=25000)
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.eval_episodes, args.checkpoint_every) < 1:
        parser.error('Step counts and episode counts must be positive.')

    # Imports follow argument parsing so --help works without the RL packages.
    import gymnasium as gym
    import numpy as np
    import torch
    import rehabbot  # noqa: F401: registers environments
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    console = sys.stdout
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out = Path.cwd() / 'coursework' / 'runs' / f'sac-learning-check-seed{args.seed}-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = Path.home() / 'rehabbot-checkpoints' / out.name
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    params = dict(learning_rate=0.0003, buffer_size=1000000,
                  learning_starts=100, batch_size=256, tau=0.005,
                  gamma=0.99, train_freq=1, gradient_steps=1,
                  ent_coef='auto', target_entropy='auto',
                  target_update_interval=1, use_sde=False)
    config = dict(purpose='intermediate learning/feasibility check, not final reproduction',
                  environment='rehabbot/rehab-reach-v0', algorithm='SAC',
                  policy='MlpPolicy', device='cpu', torch_threads=1,
                  evaluation_deterministic=False, **vars(args), params=params)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True)
    metadata = dict(started=dt.datetime.now().astimezone().isoformat(),
                    status='running', python=sys.version, executable=sys.executable,
                    platform=platform.platform(), processor=platform.processor(),
                    git_commit=git.stdout.strip(), git_status=dirty.stdout,
                    versions={k: importlib.metadata.version(k) for k in
                              ['numpy', 'torch', 'gymnasium', 'mujoco', 'stable-baselines3']},
                    limitations=[
                        'Original environment reset reseeds global NumPy with None on automatic resets; '
                        'recorded seeds do not guarantee identical reruns. This pilot leaves it unchanged.',
                        'Short-run timing is only an estimate of longer-run timing.',
                        'This single-seed intermediate run does not establish reproduction success.',
                        'Defaults/settings recovered from a saved model do not establish Figure 4 provenance.',
                        'Intermediate models can be evaluated; only the final model has a matching replay buffer. '
                        'Continuation would start a new episode and is not a bit-exact mid-episode restoration.',
                    ])
    metadata['runner_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata['checkpoint_directory'] = str(checkpoint_dir)
    metadata['checkpoints'] = []

    def save_metadata():
        (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))

    save_metadata()
    print(f'Starting {args.steps:,}-step learning check.', file=console)
    print(f'Files: {out}', file=console, flush=True)
    print(f'Model checkpoints: {checkpoint_dir}', file=console, flush=True)
    started = time.perf_counter()
    env = eval_env = None
    evaluations = []
    eval_elapsed = 0.0
    checkpoint_elapsed = 0.0
    fields = ['training_steps', 'episode', 'episode_seed', 'mass_index',
              'trajectory_index', 'return', 'episode_steps', 'success',
              'truncated', 'simulation_seconds']

    try:
        with (out / 'environment.log').open('w', buffering=1) as envlog, \
                contextlib.redirect_stdout(envlog), contextlib.redirect_stderr(envlog), \
                (out / 'evaluations.csv').open('w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fields)
            writer.writeheader()
            env = gym.make(config['environment'], render_mode=None)
            eval_env = gym.make(config['environment'], render_mode=None)
            source = Path(inspect.getfile(type(env.unwrapped)))
            metadata['environment_source'] = str(source)
            metadata['environment_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
            model = SAC('MlpPolicy', env, seed=args.seed, device='cpu', verbose=0, **params)

            def evaluate(steps):
                nonlocal eval_elapsed
                before = time.perf_counter()
                rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
                returns = []
                successes = 0
                try:
                    for ep in range(args.eval_episodes):
                        ep_seed = 100000 + args.seed * 1000 + ep
                        random.seed(ep_seed)
                        np.random.seed(ep_seed)
                        torch.manual_seed(ep_seed)
                        obs, _ = eval_env.reset(seed=ep_seed)
                        base = eval_env.unwrapped
                        mass = int(base.current_mass_idx)
                        trajectory = int(base.current_trajectory_idx)
                        t0 = float(base.data.time)
                        total, count, terminated, truncated = 0.0, 0, False, False
                        while not (terminated or truncated):
                            action, _ = model.predict(obs, deterministic=False)
                            obs, reward, terminated, truncated, _ = eval_env.step(action)
                            total += float(reward)
                            count += 1
                        writer.writerow(dict(training_steps=steps, episode=ep,
                                             episode_seed=ep_seed, mass_index=mass,
                                             trajectory_index=trajectory, **{'return': total},
                                             episode_steps=count, success=int(terminated),
                                             truncated=int(truncated),
                                             simulation_seconds=float(base.data.time) - t0))
                        returns.append(total)
                        successes += int(terminated)
                    csvfile.flush()
                finally:
                    random.setstate(rng[0])
                    np.random.set_state(rng[1])
                    torch.set_rng_state(rng[2])
                    seconds = time.perf_counter() - before
                    eval_elapsed += seconds
                row = dict(training_steps=steps, mean_return=float(np.mean(returns)),
                           sd_across_episodes=float(np.std(returns, ddof=1)) if len(returns) > 1 else None,
                           successful_episodes=successes, episodes=len(returns), seconds=seconds)
                evaluations.append(row)
                metadata['evaluations'] = evaluations
                save_metadata()
                print(f"Step {steps:,}: mean reward {row['mean_return']:.2f}; "
                      f"full sequences completed {successes}/{len(returns)}", file=console, flush=True)

            def save_checkpoint(steps, final=False):
                nonlocal checkpoint_elapsed
                before = time.perf_counter()
                target = checkpoint_dir / f'model_step_{steps}.zip'
                model.save(target)
                row = dict(training_steps=steps, model=str(target), final=final)
                if final:
                    buffer = checkpoint_dir / 'replay_buffer_final.pkl'
                    model.save_replay_buffer(buffer)
                    row['replay_buffer'] = str(buffer)
                metadata['checkpoints'].append(row)
                save_metadata()
                checkpoint_elapsed += time.perf_counter() - before
                print(f'Saved model at step {steps:,}' + (' and final replay buffer.' if final else '.'),
                      file=console, flush=True)

            class EvaluateDuringTraining(BaseCallback):
                def _on_step(self):
                    if self.num_timesteps % args.eval_every == 0:
                        evaluate(self.num_timesteps)
                    if self.num_timesteps % args.checkpoint_every == 0:
                        save_checkpoint(self.num_timesteps)
                    return True

            evaluate(0)
            eval_before_learning = eval_elapsed
            learn_start = time.perf_counter()
            model.learn(total_timesteps=args.steps, callback=EvaluateDuringTraining())
            learn_wall = time.perf_counter() - learn_start
            train_seconds = learn_wall - (eval_elapsed - eval_before_learning) - checkpoint_elapsed
            if evaluations[-1]['training_steps'] != model.num_timesteps:
                evaluate(model.num_timesteps)
            save_checkpoint(model.num_timesteps, final=True)
            per_step = train_seconds / model.num_timesteps
            eval_mean_seconds = eval_elapsed / len(evaluations)
            projections = {}
            for budget in [100000, 200000, 1000000]:
                # Evaluation every 10k steps, five episodes/checkpoint by default.
                projections[str(budget)] = (per_step * budget +
                                           (budget // 10000 + 1) * eval_mean_seconds) / 3600
            metadata.update(status='completed', actual_training_steps=model.num_timesteps,
                            train_seconds_excluding_evaluation=train_seconds,
                            evaluation_seconds=eval_elapsed, evaluations=evaluations,
                            checkpoint_seconds=checkpoint_elapsed,
                            approximate_hours_one_seed_eval_every_10k=projections)
            print(f'Training time, excluding evaluations and checkpoint saves: {train_seconds:.1f} seconds', file=console)
            for budget, hours in projections.items():
                print(f'Rough projection: {int(budget):,} steps, one seed: {hours:.2f} hours', file=console)
            print('This is a single-seed learning check. Original environment source unchanged.', file=console)
    except BaseException:
        metadata['status'] = 'failed'
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        for instance in [eval_env, env]:
            if instance is not None:
                instance.close()
        metadata['wall_clock_seconds'] = time.perf_counter() - started
        metadata['finished'] = dt.datetime.now().astimezone().isoformat()
        save_metadata()
    print(f'Saved: {out}', file=console, flush=True)


if __name__ == '__main__':
    main()
