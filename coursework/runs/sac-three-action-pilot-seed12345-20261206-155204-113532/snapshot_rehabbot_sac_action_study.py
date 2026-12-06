"""RehabBot action-interface study: three policy commands, unchanged robot.

Put this file beside rehabbot_sac_original_baseline.py in coursework/.
No arguments: physical-equivalence checks only (no training).
--pilot: checks, then a separate 20,000-step technical pilot (seed 12345).
--pilot-then-train --seed 0: checks and pilot, then FRESH 1M-step training.
--train --seed 10: checks, then one fresh 1M-step run (pilot must exist).

Does not change the author's environment, reset(), rewards, observations,
physics or six physical joints. The wrapper pads three commands with zeros.
SAC uses its original settings, including automatic target entropy: -3 here,
versus -6 in the baseline. This is a practical variant comparison, not an
entropy-controlled causal isolation. Baseline reset(None) limitations remain.
Online evaluation matches the baseline: 50 stochastic episodes every 10k,
fresh evaluation environment and no RNG isolation. Equivalence checks alone
use controlled resets. They are not benchmark evaluation episodes.

Records go to coursework/runs/; model ZIPs and final replay buffers go to
~/rehabbot-checkpoints/. Never resumes a pilot or interrupted experiment.
No installations, Git operations or rendered windows are requested.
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
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path


SEEDS = [0, 10, 50, 100, 200]
PILOT_SEED, PILOT_STEPS, MAIN_STEPS = 12345, 20000, 1000000
PROTOCOL = 'rehabbot-sac-three-action-v1'
EXPECTED_SOURCE = '78638e0facc17df6f57b5d6a63269cff180ef38c9bb19218fbd0d0840040a95a'
EXPECTED_PARAMS = dict(learning_rate=0.0003, buffer_size=1000000,
    learning_starts=100, batch_size=256, tau=0.005, gamma=0.99,
    train_freq=1, gradient_steps=1, ent_coef='auto', target_entropy='auto',
    target_update_interval=1, use_sde=False)
PACKAGES = ['numpy', 'torch', 'gymnasium', 'mujoco', 'stable-baselines3']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def stamp():
    return dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')


def assets(repo):
    envs = repo / 'rehabbot' / 'envs'
    paths = [envs / 'rehab_reach_v0.py', envs / '__init__.py',
             *sorted((envs / 'xml_files').rglob('*'))]
    return {str(p.relative_to(repo)): digest(p) for p in paths if p.is_file()}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def baseline_records(coursework, versions, original_hashes, baseline):
    """Check the actual completed controls, without changing or re-running them."""
    selected = {}
    for path in sorted((coursework / 'runs').glob('sac-original-baseline-seed*/metadata.json')):
        meta = json.loads(path.read_text())
        if meta.get('status') != 'completed' or meta.get('actual_training_steps') != MAIN_STEPS:
            continue
        config = json.loads((path.parent / 'config.json').read_text())
        seed = config.get('seed')
        if seed not in SEEDS:
            continue
        require(seed not in selected, f'Multiple completed baseline runs for seed {seed}; choose the controls explicitly before training.')
        require(meta.get('original_files_unchanged') is True,
                f'Baseline {seed} lacks a successful original-source check.')
        require(config.get('params') == EXPECTED_PARAMS and config.get('network') == [256, 256],
                f'Baseline {seed} uses different SAC settings.')
        require(config.get('eval_every') == 10000 and config.get('evaluation_episodes') == 50
                and config.get('evaluation_deterministic') is False,
                f'Baseline {seed} uses a different evaluation protocol.')
        require(meta.get('versions') == versions,
                f'Installed package versions differ from baseline seed {seed}; inspect versions before training.')
        old_hashes = {}
        for name, value in meta.get('original_file_hashes', {}).items():
            parts = Path(name).parts
            if 'rehabbot' in parts:
                # Absolute paths also contain the repository folder 'rehabbot'.
                start = next((i for i in range(len(parts)-1)
                              if parts[i:i+2] == ('rehabbot', 'envs')), None)
                if start is not None:
                    old_hashes[str(Path(*parts[start:]))] = value
        require(old_hashes == original_hashes,
                f'Original source/assets differ from baseline seed {seed}. No training started.')
        selected[seed] = dict(run_id=path.parent.name, metadata_sha256=digest(path),
                              config_sha256=digest(path.parent / 'config.json'))
    require(set(selected) == set(SEEDS), 'Expected all five completed 1M-step baseline records in coursework/runs/.')
    require(baseline.SAC_PARAMS == EXPECTED_PARAMS and baseline.EVAL_EVERY == 10000
            and baseline.EVAL_EPISODES == 50 and baseline.CHECKPOINT_EVERY == 100000,
            'The logging helper settings have changed; inspect before training.')
    return selected


def make_wrapper_class():
    import gymnasium as gym
    import numpy as np

    class ThreeActionWrapper(gym.ActionWrapper):
        def __init__(self, env):
            super().__init__(env)
            require(env.action_space.shape == (6,), 'Expected original six-action environment.')
            self.action_space = gym.spaces.Box(low=env.action_space.low[:3].copy(),
                high=env.action_space.high[:3].copy(), dtype=env.action_space.dtype)

        def action(self, action):
            action = np.asarray(action, dtype=self.action_space.dtype)
            if not self.action_space.contains(action):
                raise ValueError('Expected three finite commands within original action bounds.')
            return np.concatenate((action, np.zeros(3, dtype=action.dtype)))

    return ThreeActionWrapper


def physical_checks(out, baseline, wrapper, env_source):
    """Two original six-action envs plus wrapped env, matched full rollouts."""
    import numpy as np
    case_seeds = {}
    for seed in range(400000, 500000):
        rng = random.Random(seed)
        case_seeds.setdefault((rng.randint(0, 1), rng.randint(0, 4)), seed)
        if len(case_seeds) == 10:
            break
    require(len(case_seeds) == 10, 'Could not construct all ten exercise/mass cases.')
    report = dict(passed=False, scope='Physical-equivalence check, not benchmark data',
                  physics_atol=1e-9, observation_atol=1e-6, rtol=0, cases=[])
    commands = []
    write_json(out / 'equivalence.json', report)
    fields = ['qpos', 'qvel', 'ctrl', 'act', 'qacc', 'qacc_warmstart',
              'qfrc_actuator', 'qfrc_constraint', 'xpos', 'time']
    for (exercise, mass), case_seed in sorted(case_seeds.items()):
        envs = []
        try:
            for index in range(3):
                env = baseline.make_env()
                envs.append(wrapper(env) if index == 2 else env)
            observations = []
            for env in envs:
                require(Path(inspect.getfile(type(env.unwrapped))).resolve() == env_source.resolve(),
                        'Imported a different RehabBot checkout.')
                random.seed(case_seed)
                obs, _ = env.reset(seed=case_seed)
                base = env.unwrapped
                require((base.current_trajectory_idx, base.current_mass_idx) == (exercise, mass),
                        'Reset case selection differs from the reviewed source.')
                observations.append(obs)
            case = dict(exercise=exercise, mass=mass, reset_seed=case_seed,
                        steps=0, max_physics_error=0.0, max_observation_error=0.0,
                        max_reward_error=0.0)

            def compare_states(obs_list, rewards=None, flags=None):
                for index in (1, 2):
                    for name in fields:
                        a = np.asarray(getattr(envs[0].unwrapped.data, name))
                        b = np.asarray(getattr(envs[index].unwrapped.data, name))
                        require(bool(np.isfinite(a).all() and np.isfinite(b).all()),
                                f'Non-finite simulation state in equivalence check: {name}')
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9,
                            err_msg=f'Physical mismatch: e={exercise}, l={mass}, {name}')
                        if a.size:
                            case['max_physics_error'] = max(case['max_physics_error'], float(np.max(np.abs(a-b))))
                    np.testing.assert_allclose(obs_list[0], obs_list[index], rtol=0, atol=1e-6)
                    case['max_observation_error'] = max(case['max_observation_error'],
                        float(np.max(np.abs(obs_list[0]-obs_list[index]))))
                    np.testing.assert_array_equal(envs[0].unwrapped.model.body_mass,
                                                  envs[index].unwrapped.model.body_mass)
                    require(envs[0].unwrapped.current_target_idx == envs[index].unwrapped.current_target_idx,
                            'Target progression differs.')
                    if rewards is not None:
                        error = abs(float(rewards[0])-float(rewards[index]))
                        case['max_reward_error'] = max(case['max_reward_error'], error)
                        require(error <= 1e-9 and flags[0] == flags[index], 'Rewards or episode endings differ.')

            compare_states(observations)
            rng = np.random.default_rng(case_seed + 1000000)
            for step in range(160):
                # Zero, varied random, then bounded target-directed commands.
                low, high = envs[2].action_space.low, envs[2].action_space.high
                if step < 16:
                    active = np.zeros(3, dtype=np.float32)
                elif step < 80:
                    active = rng.uniform(low, high).astype(np.float32)
                else:
                    base = envs[0].unwrapped
                    active = np.clip(base.target_pos[base.current_target_idx][:3]
                        - observations[0][9:12], low, high).astype(np.float32)
                tails = [rng.uniform(low, high).astype(np.float32) for _ in range(2)]
                actions = [np.concatenate((active, tails[0])), np.concatenate((active, tails[1])), active]
                results = [env.step(action) for env, action in zip(envs, actions)]
                observations = [result[0] for result in results]
                compare_states(observations, [r[1] for r in results], [(bool(r[2]), bool(r[3])) for r in results])
                commands.append(dict(exercise=exercise, mass=mass, step=step+1,
                    active=active.tolist(), tail_a=tails[0].tolist(), tail_b=tails[1].tolist()))
                case['steps'] += 1
                if results[0][2] or results[0][3]:
                    break
            require(case['steps'] > 0, 'Empty physical test case.')
            report['cases'].append(case)
            write_json(out / 'equivalence.json', report)
        finally:
            for env in envs:
                env.close()
    # Also make invalid-command handling an explicit pre-training check.
    env = wrapper(baseline.make_env())
    try:
        for invalid in [np.zeros(6), [float('nan'), 0, 0], [1, 0, 0]]:
            try:
                env.action(invalid)
            except ValueError:
                pass
            else:
                raise RuntimeError('Wrapper accepted an invalid command.')
    finally:
        env.close()
    write_json(out / 'equivalence_commands.json', commands)
    report.update(passed=True, invalid_actions_rejected=True,
                  note='Agreement for these controlled cases supports the source audit; not a proof for every possible trajectory.')
    write_json(out / 'equivalence.json', report)
    return report


def architecture(model, dimension):
    row = dict(action_dimension=int(model.action_space.shape[0]),
               observation_dimension=int(model.observation_space.shape[0]),
               actor_mean_outputs=int(model.actor.mu.out_features),
               actor_log_std_outputs=int(model.actor.log_std.out_features),
               critic_inputs=int(model.critic.q_networks[0][0].in_features),
               target_entropy=float(model.target_entropy),
               actor_parameters=sum(p.numel() for p in model.actor.parameters()),
               critic_parameters=sum(p.numel() for p in model.critic.parameters()))
    require((row['action_dimension'], row['observation_dimension'], row['actor_mean_outputs'],
             row['actor_log_std_outputs'], row['critic_inputs'], row['target_entropy']) ==
            (dimension, 23, dimension, dimension, 23+dimension, -float(dimension)),
            'Unexpected SAC actor, critic or target-entropy configuration.')
    return row


def health_callback(path):
    import numpy as np
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    class HealthCheck(BaseCallback):
        def __init__(self):
            super().__init__()
            self.seen = set()
            self.rows = 0

        def check(self):
            for name, parameter in self.model.policy.named_parameters():
                require(bool(torch.isfinite(parameter).all()), f'Non-finite policy parameter: {name}')
            require(bool(torch.isfinite(self.model.log_ent_coef).all()), 'Non-finite entropy coefficient.')
            row = dict(training_steps=int(self.model.num_timesteps), updates=int(self.model._n_updates))
            for name in ['train/actor_loss', 'train/critic_loss', 'train/ent_coef', 'train/ent_coef_loss']:
                value = self.model.logger.name_to_value.get(name)
                if value is not None:
                    require(bool(np.isfinite(value)), f'Non-finite SAC training diagnostic: {name}')
                    row[name] = float(value)
                    self.seen.add(name)
            with path.open('a') as handle:
                handle.write(json.dumps(row, allow_nan=False) + '\n')
            self.rows += 1

        def _on_step(self):
            require(bool(np.isfinite(self.locals['actions']).all()), 'Non-finite sampled action.')
            if self.num_timesteps % 1000 == 0:
                self.check()
            return True

    return HealthCheck()


def plot_curve(out, evaluations, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([r['training_steps'] for r in evaluations], [r['mean_return'] for r in evaluations])
    ax.set(xlabel='Training steps', ylabel='Mean evaluation return',
           title=f'RehabBot: three-command SAC, initialization seed {seed}')
    ax.grid(alpha=0.2)
    fig.text(0.12, 0.01, '50 stochastic episodes per point; single run, no across-seed uncertainty band.', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for suffix in ['png', 'pdf']:
        fig.savefig(out / f'learning_curve.{suffix}', dpi=180)
    plt.close(fig)


def train_run(coursework, baseline, wrapper, versions, originals, controls, preflight,
              seed, pilot, console):
    import numpy as np
    from stable_baselines3 import SAC
    steps = PILOT_STEPS if pilot else MAIN_STEPS
    kind = 'three-action-pilot' if pilot else 'three-action'
    out = coursework / 'runs' / f'sac-{kind}-seed{seed}-{stamp()}'
    out.mkdir(parents=True)
    models = Path.home() / 'rehabbot-checkpoints' / out.name
    models.mkdir(parents=True, exist_ok=False)
    config = dict(protocol=PROTOCOL, purpose='technical-pilot' if pilot else 'contribution-main',
        initialization_seed=seed, seed=seed, steps=steps, planned_seeds=SEEDS,
        pilot_excluded_from_results=pilot, fresh_training=True, environment=baseline.ENV_ID,
        action_dimension=3, original_action_dimension=6, observation_dimension=23,
        policy='MlpPolicy', network=[256, 256], device='cpu', torch_threads=1,
        params=EXPECTED_PARAMS, resolved_target_entropy=-3.0, baseline_target_entropy=-6.0,
        eval_every=10000, evaluation_episodes=50, evaluation_deterministic=False,
        evaluation_episode_seeds=None, checkpoint_every=100000,
        original_resets_unchanged=True, preflight=preflight if isinstance(preflight, dict) else str(preflight), baseline_controls=controls,
        primary_outcome='Final 1M-checkpoint full-sequence completion under the later common balanced evaluation.',
        working_hypothesis='Three-command mean completion exceeds six-command mean by at least 5 percentage points.',
        common_evaluation_plan='Later: 100 stochastic attempts per policy/checkpoint, ten per exercise/mass combination; same suite for both conditions.',
        interpretation='Practical three-command SAC variant with automatic entropy, not an entropy-controlled ablation.')
    write_json(out / 'config.json', config)
    for path in [Path(__file__), Path(baseline.__file__)]:
        (out / ('snapshot_' + path.name)).write_bytes(path.read_bytes())
    inventory = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions() if d.metadata['Name'])
    (out / 'package_inventory.txt').write_text('\n'.join(inventory) + '\n')
    meta = dict(status='starting', run_id=out.name, protocol=PROTOCOL,
        started=dt.datetime.now().astimezone().isoformat(), python=sys.version,
        executable=sys.executable, platform=platform.platform(), processor=platform.processor(),
        versions=versions, original_file_hashes=originals, checkpoint_directory=str(models),
        runner_sha256=digest(Path(__file__)), baseline_helper_sha256=digest(Path(baseline.__file__)),
        evaluations=[], checkpoints=[], limitations=[
            'Original reset(None) NumPy reseeding and Python-random task selection retained; exact reruns are not guaranteed.',
            'Automatic target entropy changes from -6 to -3 with the action dimension.',
            'Known original observation-space bound warnings retained without clipping.',
            'Online evaluation is stochastic and unbalanced, as in the baseline. Common balanced evaluation is a later analysis.',
            'Only final checkpoint has a matching replay buffer; no interrupted-run resume implemented.'])
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        meta['cpu_model'] = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith('model name')), None)
    for key, command in [('git_commit', ['git', 'rev-parse', 'HEAD']), ('git_status', ['git', 'status', '--porcelain'])]:
        proc = subprocess.run(command, cwd=coursework.parent, capture_output=True, text=True)
        meta[key] = proc.stdout.strip() if proc.returncode == 0 else None
    started = time.perf_counter()
    training_seconds = evaluation_seconds = checkpoint_seconds = 0.0
    env = None
    model = None
    write_json(out / 'metadata.json', meta)
    print(f'Records: {out}', file=console, flush=True)
    try:
        with contextlib.ExitStack() as stack:
            envlog = stack.enter_context((out / 'environment.log').open('w', buffering=1))
            stack.enter_context(contextlib.redirect_stdout(envlog))
            stack.enter_context(contextlib.redirect_stderr(envlog))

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
            _, _, log_episode = csv_output('training_episodes.csv', reset_fields + ['episode_steps', 'return', 'success', 'truncated'])
            eval_writer, eval_file, _ = csv_output('evaluations.csv', baseline.EVAL_FIELDS)
            random_writer, random_file, _ = csv_output('random_baseline.csv', baseline.EVAL_FIELDS)
            env = wrapper(baseline.make_env(on_episode=log_episode, on_reset=log_reset))
            # The main model is newly initialized; it never loads the pilot.
            model = SAC('MlpPolicy', env, seed=seed, device='cpu', verbose=0,
                        policy_kwargs=dict(net_arch=[256, 256]), **EXPECTED_PARAMS)
            meta['architecture'] = architecture(model, 3)
            health = health_callback(out / 'training_health.jsonl')
            meta['status'] = 'running'
            write_json(out / 'metadata.json', meta)
            print(f'Starting FRESH {"technical pilot (excluded from results)" if pilot else "THREE-COMMAND SAC"}: '
                  f'seed {seed}, {steps:,} training steps.', file=console, flush=True)

            def run_evaluation(step, random_actions=False):
                nonlocal evaluation_seconds
                start = time.perf_counter()
                evaluation_env = wrapper(baseline.make_env())
                try:
                    row = baseline.evaluate(model, evaluation_env, step,
                        random_writer if random_actions else eval_writer,
                        random_file if random_actions else eval_file, random_actions=random_actions)
                finally:
                    evaluation_env.close()
                evaluation_seconds += time.perf_counter()-start
                if random_actions:
                    meta['random_baseline'] = row
                else:
                    meta['evaluations'].append(row)
                write_json(out / 'metadata.json', meta)
                print(f'{"Random actions" if random_actions else f"Step {step:,}"}: '
                      f'mean reward {row["mean_return"]:.2f}; full sequences '
                      f'{row["successful_episodes"]}/{row["episodes"]}; '
                      f'mean targets {row["mean_targets_reached"]:.2f}/10', file=console, flush=True)

            def save_checkpoint(step, final=False):
                nonlocal checkpoint_seconds
                start = time.perf_counter()
                path = models / f'model_step_{step}.zip'
                model.save(path)
                row = dict(training_steps=step, model=str(path), final=final)
                if final:
                    buffer_path = models / 'replay_buffer_final.pkl'
                    model.save_replay_buffer(buffer_path)
                    row['replay_buffer'] = str(buffer_path)
                meta['checkpoints'].append(row)
                checkpoint_seconds += time.perf_counter()-start
                write_json(out / 'metadata.json', meta)
                print(f'Saved model at step {step:,}' + (' and final replay buffer.' if final else '.'), file=console, flush=True)
                return path

            while model.num_timesteps < steps:
                start = time.perf_counter()
                model.learn(total_timesteps=min(10000, steps-model.num_timesteps),
                            reset_num_timesteps=False, callback=health)
                training_seconds += time.perf_counter()-start
                health.check()
                step = int(model.num_timesteps)
                meta.update(actual_training_steps=step, main_training_seconds=training_seconds)
                run_evaluation(step)
                if step % 100000 == 0 and step < steps:
                    save_checkpoint(step)
            require(model._n_updates > 0 and {'train/actor_loss', 'train/critic_loss', 'train/ent_coef'} <= health.seen,
                    'Missing finite training-loss or entropy diagnostics; pipeline stopped.')
            saved = save_checkpoint(int(model.num_timesteps), final=True)
            if pilot:
                # Serialization check uses only the pilot, after its training.
                obs, _ = env.reset()
                expected, _ = model.predict(obs, deterministic=True)
                reload_env = wrapper(baseline.make_env())
                try:
                    restored = SAC.load(saved, env=reload_env, device='cpu')
                    architecture(restored, 3)
                    actual, _ = restored.predict(obs, deterministic=True)
                    np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-6)
                    require(reload_env.action_space.contains(actual), 'Reloaded policy emitted invalid commands.')
                    restored.load_replay_buffer(models / 'replay_buffer_final.pkl')
                    require(restored.replay_buffer.size() == model.replay_buffer.size(), 'Replay buffer reload size mismatch.')
                    meta['serialization_check'] = dict(passed=True, deterministic_action_max_error=float(np.max(np.abs(expected-actual))),
                        replay_entries=int(restored.replay_buffer.size()))
                    reload_writer, reload_file, _ = csv_output('reload_evaluation.csv', baseline.EVAL_FIELDS)
                    reload_start = time.perf_counter()
                    meta['reload_evaluation'] = baseline.evaluate(restored, reload_env, steps,
                        reload_writer, reload_file)
                    evaluation_seconds += time.perf_counter()-reload_start
                    require(meta['reload_evaluation']['episodes'] == 50,
                            'Reloaded policy did not finish its technical evaluation.')
                    del restored
                finally:
                    reload_env.close()
            else:
                # Auxiliary random evaluation after training, matching control.
                run_evaluation(0, random_actions=True)
            meta.update(training_completed=True, gradient_updates=int(model._n_updates),
                        finite_diagnostics=sorted(health.seen), status='completed')
            try:
                plot_curve(out, meta['evaluations'], seed)
                meta['plot_status'] = 'completed'
            except Exception:
                (out / 'plot_error.txt').write_text(traceback.format_exc())
                meta['plot_status'] = 'failed; raw results and models saved'
    except BaseException as exc:
        meta['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if env is not None:
            env.close()
        unchanged = assets(coursework.parent) == originals
        meta.update(finished=dt.datetime.now().astimezone().isoformat(),
            wall_clock_seconds=time.perf_counter()-started, main_training_seconds=training_seconds,
            evaluation_seconds=evaluation_seconds, checkpoint_seconds=checkpoint_seconds,
            original_files_unchanged=unchanged)
        if not unchanged:
            meta['status'] = 'failed'
        write_json(out / 'metadata.json', meta)
        print(f'Status: {meta["status"]}. Records: {out}', file=console, flush=True)
    require(meta['status'] == 'completed', 'Run did not finish successfully; no next stage started.')
    require(unchanged, 'Original source/assets changed during this run; pipeline stopped.')
    print(f'Training: {training_seconds/3600:.2f} hours; evaluation: {evaluation_seconds/60:.1f} minutes.', file=console, flush=True)
    del model
    gc.collect()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--pilot', action='store_true')
    modes.add_argument('--pilot-then-train', action='store_true')
    modes.add_argument('--train', action='store_true')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=0)
    args = parser.parse_args()
    coursework = Path(__file__).resolve().parent
    source = coursework.parent / 'rehabbot' / 'envs' / 'rehab_reach_v0.py'
    require(source.is_file(), 'Save this script inside ~/projects/rehabbot/coursework/.')
    require(digest(source) == EXPECTED_SOURCE, 'Environment source differs from the reviewed original. Nothing trained.')
    require((coursework / 'rehabbot_sac_original_baseline.py').is_file(), 'Keep the existing baseline logging helper beside this file.')
    if args.train or args.pilot_then_train:
        for path in (coursework / 'runs').glob(f'sac-three-action-seed{args.seed}-*/metadata.json'):
            meta = json.loads(path.read_text())
            require(meta.get('status') != 'completed', f'A completed contribution run already exists for seed {args.seed}: {path.parent.name}')
    import rehabbot_sac_original_baseline as baseline
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    originals = assets(coursework.parent)
    controls = baseline_records(coursework, versions, originals, baseline)
    require(digest(source) == EXPECTED_SOURCE, 'Original source changed during startup.')
    console = sys.stdout
    out = coursework / 'runs' / f'action-interface-check-{stamp()}'
    out.mkdir(parents=True)
    (out / 'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    checkmeta = dict(status='checking', started=dt.datetime.now().astimezone().isoformat(),
                    versions=versions, baseline_controls=controls, original_file_hashes=originals,
                    runner_sha256=digest(Path(__file__)), requested_mode=vars(args))
    write_json(out / 'metadata.json', checkmeta)
    print('Checking the unchanged robot across all 10 exercise/mass combinations; no training yet.', flush=True)
    try:
        with (out / 'environment.log').open('w', buffering=1) as handle, \
                contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            import torch
            import rehabbot  # noqa: F401
            from stable_baselines3 import SAC
            torch.set_num_threads(1)
            wrapper = make_wrapper_class()
            physical_checks(out, baseline, wrapper, source)
            checkmeta['architecture'] = []
            for dimension in [6, 3]:
                env = baseline.make_env()
                if dimension == 3:
                    env = wrapper(env)
                try:
                    model = SAC('MlpPolicy', env, seed=PILOT_SEED, device='cpu', verbose=0,
                        policy_kwargs=dict(net_arch=[256, 256]), **EXPECTED_PARAMS)
                    checkmeta['architecture'].append(architecture(model, dimension))
                    del model
                finally:
                    env.close()
                gc.collect()
        require(assets(coursework.parent) == originals, 'Original files changed during checks.')
        checkmeta.update(status='completed', original_files_unchanged=True)
    except BaseException as exc:
        checkmeta['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        checkmeta['finished'] = dt.datetime.now().astimezone().isoformat()
        write_json(out / 'metadata.json', checkmeta)
    print(f'Physical equivalence and SAC dimension checks PASSED. Records: {out}', flush=True)
    pilot_path = None
    if args.pilot or args.pilot_then_train:
        pilot_path = train_run(coursework, baseline, wrapper, versions, originals, controls, out,
                               PILOT_SEED, True, console)
        print('20,000-step technical pilot PASSED. It is excluded from the experiment.', flush=True)
    elif args.train:
        for path in sorted((coursework / 'runs').glob('sac-three-action-pilot-seed12345-*/metadata.json')):
            meta = json.loads(path.read_text())
            if (meta.get('status') == 'completed' and meta.get('actual_training_steps') == PILOT_STEPS
                    and meta.get('serialization_check', {}).get('passed') is True
                    and meta.get('runner_sha256') == digest(Path(__file__))
                    and meta.get('versions') == versions and meta.get('original_files_unchanged') is True):
                pilot_path = path.parent
        require(pilot_path is not None, 'Run --pilot or --pilot-then-train once with this script before --train.')
    if args.train or args.pilot_then_train:
        print(f'Starting the independent main experiment for seed {args.seed}; allow roughly 4 hours. '
              'Keep the laptop plugged in, awake and open.', flush=True)
        result = train_run(coursework, baseline, wrapper, versions, originals, controls,
                           dict(physical_checks=str(out), technical_pilot=str(pilot_path)),
                           args.seed, False, console)
        print(f'Contribution seed {args.seed} completed. Keep all results. Records: {result}', flush=True)
    elif not args.pilot:
        print('Checks only: no training requested. Use --pilot-then-train --seed 0 for the first full run.', flush=True)


if __name__ == '__main__':
    main()
