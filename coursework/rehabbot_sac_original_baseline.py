"""Original-reset SAC baseline for the supplied RehabBot right-arm environment.

Save in coursework/ and run from the repository:
    python coursework/rehabbot_sac_original_baseline.py --seed 0

This command performs ONE 2,100-step execution check, then starts a fresh
1M-step SAC run. --check-only stops after the short check. Run initialization
seeds 0, 10, 50, 100, 200 separately for the five-run SAC component of Figure 4.
Seed plan amended on 2026-12-04 to the user's chosen values before the remaining
runs. The completed seed 0 run is retained; no result was discarded.

No seed-handling correction: original reset() is called unchanged, including
its global NumPy reseeding and Python-random task selection. The seed passed
to SAC controls initialization, but original automatic reset(None) means
identical reruns are NOT guaranteed. This limitation is explicitly recorded.
The execution check is not a test or claim of exact repeatability.

The runner adds logging/checkpoints/plots, leaving SAC, actions, rewards,
observations, bounds, physics and original source files unchanged. It uses
1M training steps / five runs from the paper; the supplied comparison code
currently uses 1.5M steps / ten repetitions. Evaluation follows that code's
50 stochastic episodes per 10k training steps, with unseeded reset calls and
a fresh evaluation environment for every checkpoint. No RNG isolation or
fixed evaluation suite is added. An auxiliary random-action evaluation is
performed AFTER training; it does not alter the main training stream.

Exact Figure 4 provenance is incomplete: the paper does not specify its arm
or exact configuration. Settings match the supplied SAC checkpoint/default
comparison code. Document this operational choice rather than claim exact
reconstruction of undocumented details. No contribution is implemented.

Records: coursework/runs/. Models/buffers: ~/rehabbot-checkpoints/.
No automatic Git operations, no resume, no bit-exact restoration guarantee.
"""
import argparse
import contextlib
import csv
import datetime as dt
import gc
import hashlib
import importlib.metadata
import inspect
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path


ENV_ID = 'rehabbot/rehab-reach-v0'
ORIGINAL_ENV_SHA256 = '78638e0facc17df6f57b5d6a63269cff180ef38c9bb19218fbd0d0840040a95a'
SAC_PARAMS = dict(learning_rate=0.0003, buffer_size=1000000,
                  learning_starts=100, batch_size=256, tau=0.005, gamma=0.99,
                  train_freq=1, gradient_steps=1, ent_coef='auto',
                  target_entropy='auto', target_update_interval=1, use_sde=False)
EVAL_EPISODES = 50
EVAL_EVERY = 10000
CHECKPOINT_EVERY = 100000
PREFLIGHT_STEPS = 2100
EVAL_FIELDS = ['training_steps', 'episode', 'episode_seed', 'mass_index',
               'trajectory_index', 'return', 'episode_steps', 'success',
               'truncated', 'simulation_seconds', 'targets_reached', 'targets_total']


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def make_env(on_episode=None, on_reset=None):
    import gymnasium as gym

    class RecordedResets(gym.Wrapper):
        def __init__(self):
            super().__init__(gym.make(ENV_ID, render_mode=None))
            self.total_steps = 0
            self.episode_number = 0

        def reset(self, *, seed=None, options=None):
            # Forward the seed exactly as received. Automatic resets retain
            # seed=None and the original global-RNG side effects.
            obs, info = self.env.reset(seed=seed, options=options)
            chosen = seed
            self.episode_steps, self.episode_return = 0, 0.0
            self.episode_number += 1
            self.episode_info = dict(episode=self.episode_number, episode_seed=chosen,
                mass_index=int(self.unwrapped.current_mass_idx),
                trajectory_index=int(self.unwrapped.current_trajectory_idx))
            if on_reset:
                on_reset(dict(training_steps=self.total_steps, **self.episode_info))
            return obs, info

        def step(self, action):
            import numpy as np
            obs, reward, terminated, truncated, info = self.env.step(action)
            if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
                raise ValueError('Non-finite observation or reward; run stopped and recorded.')
            self.total_steps += 1
            self.episode_steps += 1
            self.episode_return += float(reward)
            if (terminated or truncated) and on_episode:
                on_episode(dict(training_steps=self.total_steps, **self.episode_info,
                    episode_steps=self.episode_steps, **{'return': self.episode_return},
                    success=int(terminated), truncated=int(truncated)))
            return obs, reward, terminated, truncated, info

    return RecordedResets()


def execution_check(console):
    """Short execution/finite-value check, not an exact-repeatability test."""
    from stable_baselines3 import SAC
    start = time.perf_counter()
    print(f'Execution check: {PREFLIGHT_STEPS:,} training steps; original resets unchanged.',
          file=console, flush=True)
    env = make_env()
    try:
        model = SAC('MlpPolicy', env, seed=12345, device='cpu', verbose=0,
                    policy_kwargs=dict(net_arch=[256, 256]), **SAC_PARAMS)
        model.learn(total_timesteps=PREFLIGHT_STEPS)
        result = dict(passed=True, initialization_seed=12345,
                      training_steps=int(model.num_timesteps),
                      seconds=time.perf_counter()-start,
                      scope='Execution check only; identical reruns are not guaranteed by the original reset.')
        del model
    finally:
        env.close()
    gc.collect()
    print('Execution check PASSED.', file=console, flush=True)
    return result


def evaluate(model, env, steps, writer, file_handle, random_actions=False):
    # Mirrors the comparison script: reset() without a seed, stochastic
    # model.predict(), and 50 episodes. Do not isolate/fix the original RNGs.
    import numpy as np
    rows = []
    for episode in range(EVAL_EPISODES):
        obs, _ = env.reset()
        base = env.unwrapped
        mass, trajectory = int(base.current_mass_idx), int(base.current_trajectory_idx)
        t0 = float(base.data.time)
        total, count = 0.0, 0
        while True:
            if random_actions:
                action = np.random.uniform(env.action_space.low, env.action_space.high).astype(env.action_space.dtype)
            else:
                action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            count += 1
            if terminated or truncated:
                break
            if count >= 1000:
                raise RuntimeError('Expected the registered 1000-step episode limit.')
        targets = len(base.target_pos)
        row = dict(training_steps=steps, episode=episode, episode_seed=None,
                   mass_index=mass, trajectory_index=trajectory, **{'return': total},
                   episode_steps=count, success=int(terminated), truncated=int(truncated),
                   simulation_seconds=float(base.data.time)-t0,
                   targets_reached=targets if terminated else int(base.current_target_idx),
                   targets_total=targets)
        writer.writerow(row)
        rows.append(row)
    file_handle.flush()
    values = [r['return'] for r in rows]
    return dict(training_steps=steps, mean_return=float(np.mean(values)),
                sd_across_episodes=float(np.std(values, ddof=1)),
                successful_episodes=sum(r['success'] for r in rows), episodes=len(rows),
                mean_targets_reached=float(np.mean([r['targets_reached'] for r in rows])))


def make_plot(out, evaluations, seed, random_mean):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([r['training_steps'] for r in evaluations], [r['mean_return'] for r in evaluations],
            color='#2563eb', label=f'SAC: training seed {seed}')
    ax.axhline(random_mean, color='#64748b', linestyle='--', label='Uniform random-action evaluation')
    ax.set(xlabel='Training steps', ylabel='Mean evaluation return (higher is better)',
           title=f'RehabBot right-arm SAC: one training seed ({seed})')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.text(0.13, 0.01, '50 evaluation episodes per point. This figure has no across-seed variability band.', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'learning_curve.{extension}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[0, 10, 50, 100, 200], default=0)
    parser.add_argument('--steps', type=int, default=1000000)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive.')
    coursework = Path(__file__).resolve().parent
    if not (coursework.parent / 'rehabbot' / 'envs' / 'rehab_reach_v0.py').is_file():
        parser.error('Place this file in your RehabBot repository\'s coursework folder.')
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    kind = 'original-execution-check' if args.check_only else 'original-baseline'
    out = coursework / 'runs' / f'sac-{kind}-seed{args.seed}-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = Path.home() / 'rehabbot-checkpoints' / out.name
    config = dict(protocol='rehabbot-sac-right-arm-original-reset-v1', purpose=kind,
                  paper_target='SAC component of Figure 4', planned_training_seeds=[0, 10, 50, 100, 200],
                  seed_plan_note='2026-12-04: completed seed 0 retained; user chose remaining IDs 10, 50, 100, 200 before their runs.',
                  environment=ENV_ID, algorithm='SAC', policy='MlpPolicy', network=[256, 256],
                  device='cpu', torch_threads=1, **vars(args), eval_every=EVAL_EVERY,
                  evaluation_episodes=EVAL_EPISODES, evaluation_episode_seeds=None,
                  evaluation_deterministic=False, checkpoint_every=CHECKPOINT_EVERY,
                  execution_check_steps=PREFLIGHT_STEPS, params=SAC_PARAMS,
                  seeding_correction=None, initialization_seed=args.seed,
                  observation_handling='Original values and space metadata unchanged; known z bound warnings retained.',
                  evaluation_protocol='50 stochastic episodes; reset() without an explicit seed, as in the comparison script.',
                  continuation='Fresh training; does not resume the earlier 100k pilot.')
    write_json(out / 'config.json', config)
    (out / 'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    metadata = dict(started=dt.datetime.now().astimezone().isoformat(), status='starting',
                    run_id=out.name, python=sys.version, executable=sys.executable,
                    platform=platform.platform(), processor=platform.processor(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    evaluations=[], checkpoints=[], limitations=[
                        'Paper Figure 4 does not explicitly identify its arm and exact configuration.',
                        'SAC settings match the supplied model/default comparison code, not proven Figure 4 provenance.',
                        'Paper uses 1M steps/5 seeds; comparison script currently uses 1.5M steps/10 repetitions.',
                        'Only the SB3 initialization seed is controlled. Original reset(None) reseeds global NumPy from entropy; exact reruns are not guaranteed.',
                        'SB3/MuJoCo/software versions may differ from the authors; see versions and package_inventory.txt.',
                        'Known out-of-space height observations are retained, with no clipping or normalization.',
                        'Only final model has a matching replay buffer. No exact interrupted-run restoration is implemented.',
                        'The five run labels refer to SB3 initialization seeds, not fully controlled environment random streams. A completed run does not establish a successful paper match.',
                    ])
    for name, command in [('git_commit', ['git', 'rev-parse', 'HEAD']),
                          ('git_status', ['git', 'status', '--porcelain'])]:
        result = subprocess.run(command, cwd=coursework.parent, text=True, capture_output=True)
        metadata[name] = result.stdout.strip() if result.returncode == 0 else None
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        metadata['cpu_model'] = next((s.split(':', 1)[1].strip() for s in cpuinfo.read_text().splitlines()
                                      if s.startswith('model name')), None)
    started = time.perf_counter()
    console = sys.stdout
    train_env = eval_env = None
    original_hashes = {}
    train_seconds = eval_seconds = checkpoint_seconds = 0.0
    print(f'Run records: {out}', flush=True)
    write_json(out / 'metadata.json', metadata)
    try:
        import numpy as np
        import torch
        import rehabbot  # noqa: F401
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        metadata['versions'] = {k: importlib.metadata.version(k) for k in
                                ['numpy', 'torch', 'gymnasium', 'mujoco', 'stable-baselines3']}
        inventory = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()
                           if d.metadata['Name'])
        (out / 'package_inventory.txt').write_text('\n'.join(inventory) + '\n')
        env_source = coursework.parent / 'rehabbot' / 'envs' / 'rehab_reach_v0.py'
        for path in [env_source, env_source.parent / '__init__.py',
                     *sorted((env_source.parent / 'xml_files').rglob('*'))]:
            if path.is_file():
                original_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata['environment_source_sha256'] = original_hashes[str(env_source)]
        metadata['matches_reviewed_original_environment'] = original_hashes[str(env_source)] == ORIGINAL_ENV_SHA256
        metadata['original_file_hashes'] = original_hashes
        metadata['status'] = 'checking'
        write_json(out / 'metadata.json', metadata)
        with (out / 'environment.log').open('w', buffering=1) as envlog, \
                contextlib.redirect_stdout(envlog), contextlib.redirect_stderr(envlog):
            metadata['execution_check'] = execution_check(console)
            write_json(out / 'execution_check.json', metadata['execution_check'])
            if args.check_only:
                metadata['status'] = 'completed'
                return
            if not metadata['matches_reviewed_original_environment']:
                raise RuntimeError('The environment source differs from the reviewed original. '
                                   'Main training has not started; inspect this before calling it the baseline.')
            checkpoint_dir.mkdir(parents=True, exist_ok=False)
            metadata['checkpoint_directory'] = str(checkpoint_dir)
            with contextlib.ExitStack() as stack:
                def csv_output(name, fields):
                    handle = stack.enter_context((out / name).open('w', newline='', buffering=1))
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    def add(row):
                        writer.writerow(row)
                        handle.flush()
                    return writer, handle, add
                reset_fields = ['training_steps', 'episode', 'episode_seed', 'mass_index', 'trajectory_index']
                _, _, log_reset = csv_output('training_resets.csv', reset_fields)
                _, _, log_episode = csv_output('training_episodes.csv', reset_fields +
                                             ['episode_steps', 'return', 'success', 'truncated'])
                eval_writer, eval_file, _ = csv_output('evaluations.csv', EVAL_FIELDS)
                random_writer, random_file, _ = csv_output('random_baseline.csv', EVAL_FIELDS)
                train_env = make_env(on_episode=log_episode, on_reset=log_reset)
                loaded_source = Path(inspect.getfile(type(train_env.unwrapped))).resolve()
                if loaded_source != env_source.resolve():
                    raise RuntimeError(f'Imported a different RehabBot checkout: {loaded_source}')
                model = SAC('MlpPolicy', train_env, seed=args.seed, device='cpu', verbose=0,
                            policy_kwargs=dict(net_arch=[256, 256]), **SAC_PARAMS)
                metadata['status'] = 'running'

                def run_evaluation(step, random_actions=False):
                    nonlocal eval_seconds
                    start = time.perf_counter()
                    # Fresh evaluation environment for each checkpoint, as in
                    # the supplied comparison script. Original reset semantics.
                    checkpoint_env = make_env()
                    try:
                        row = evaluate(model, checkpoint_env, step,
                                       random_writer if random_actions else eval_writer,
                                       random_file if random_actions else eval_file,
                                       random_actions=random_actions)
                    finally:
                        checkpoint_env.close()
                    eval_seconds += time.perf_counter()-start
                    if random_actions:
                        metadata['random_baseline'] = row
                        label = 'Random-action baseline'
                    else:
                        metadata['evaluations'].append(row)
                        label = f'Step {step:,}'
                    write_json(out / 'metadata.json', metadata)
                    print(f"{label}: mean reward {row['mean_return']:.2f}; "
                          f"full sequences {row['successful_episodes']}/{row['episodes']}; "
                          f"mean targets reached {row['mean_targets_reached']:.2f}/10",
                          file=console, flush=True)

                def save_checkpoint(step, final=False):
                    nonlocal checkpoint_seconds
                    start = time.perf_counter()
                    path = checkpoint_dir / f'model_step_{step}.zip'
                    model.save(path)
                    row = dict(training_steps=step, model=str(path), final=final)
                    if final:
                        buffer = checkpoint_dir / 'replay_buffer_final.pkl'
                        model.save_replay_buffer(buffer)
                        row['replay_buffer'] = str(buffer)
                    metadata['checkpoints'].append(row)
                    write_json(out / 'metadata.json', metadata)
                    checkpoint_seconds += time.perf_counter()-start
                    print(f'Saved model at step {step:,}' + (' and final replay buffer.' if final else '.'),
                          file=console, flush=True)

                print(f'Starting FRESH SAC training seed {args.seed}: {args.steps:,} steps. '
                      '50 evaluation attempts per checkpoint.', file=console, flush=True)
                while model.num_timesteps < args.steps:
                    count = min(EVAL_EVERY, args.steps-model.num_timesteps)
                    start = time.perf_counter()
                    model.learn(total_timesteps=count, reset_num_timesteps=False)
                    train_seconds += time.perf_counter()-start
                    step = int(model.num_timesteps)
                    metadata.update(actual_training_steps=step, training_seconds=train_seconds)
                    run_evaluation(step)
                    if step % CHECKPOINT_EVERY == 0 and step < args.steps:
                        save_checkpoint(step)
                save_checkpoint(int(model.num_timesteps), final=True)
                metadata['training_completed'] = True
                # Auxiliary comparison after main training only, so it cannot
                # affect the training random stream or Figure 4 learning curve.
                run_evaluation(0, random_actions=True)
                try:
                    make_plot(out, metadata['evaluations'], args.seed,
                              metadata['random_baseline']['mean_return'])
                except Exception:
                    (out / 'plot_error.txt').write_text(traceback.format_exc())
                    metadata['plot_status'] = 'failed; trained model and raw data saved'
                else:
                    metadata['plot_status'] = 'completed'
                metadata['status'] = 'completed'
                print(f'Completed seed {args.seed}: {model.num_timesteps:,} main training steps.', file=console)
                print(f'Main training only: {train_seconds/3600:.2f} hours; '
                      f'evaluations: {eval_seconds/60:.1f} minutes.', file=console)
                print('Keep all five seeds, including weak results. Compare the five-seed curve with the paper.', file=console)
    except BaseException as exc:
        metadata['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        for env in [eval_env, train_env]:
            if env is not None:
                env.close()
        metadata.update(finished=dt.datetime.now().astimezone().isoformat(),
                        wall_clock_seconds=time.perf_counter()-started,
                        main_training_seconds=train_seconds, evaluation_seconds=eval_seconds,
                        checkpoint_seconds=checkpoint_seconds)
        if original_hashes:
            metadata['original_files_unchanged'] = all(
                Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
                for p, h in original_hashes.items())
        write_json(out / 'metadata.json', metadata)
        print(f"Status: {metadata['status']}. Records: {out}", file=console, flush=True)


if __name__ == '__main__':
    main()
