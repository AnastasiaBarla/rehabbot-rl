"""Record observation bounds and reset seeding behaviour, without training.

Save in coursework/ and run from the RehabBot repository:
    python coursework/check_rehabbot_environment.py

Uses the original right-arm environment without editing it. Five short
zero-action episodes are diagnostics, not a policy-performance baseline.
Reports and captured environment output go into coursework/runs/.
"""
import contextlib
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
    started = time.perf_counter()
    coursework = Path(__file__).resolve().parent
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out = coursework / 'runs' / f'environment-check-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', started=dt.datetime.now().astimezone().isoformat(),
                  purpose='Environment diagnostic only; no model training or performance comparison',
                  environment='rehabbot/rehab-reach-v0', action='six zeros at every step',
                  episode_seeds=list(range(100000, 100005)), max_steps_per_episode=1000,
                  python=sys.version, platform=platform.platform(), executable=sys.executable,
                  diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    console = sys.stdout
    env = None
    source = None
    print('Checking observation ranges and episode resets. No training.', flush=True)
    try:
        import gymnasium as gym
        import numpy as np
        import rehabbot  # noqa: F401: registers the original environment

        report['versions'] = {name: importlib.metadata.version(name) for name in
                              ['numpy', 'gymnasium', 'mujoco', 'stable-baselines3', 'torch']}
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=coursework,
                                text=True, capture_output=True)
        report['git_commit'] = result.stdout.strip() if result.returncode == 0 else None
        result = subprocess.run(['git', 'status', '--porcelain'], cwd=coursework,
                                text=True, capture_output=True)
        report['git_status'] = result.stdout if result.returncode == 0 else None
        labels = ([f'target robot joint {i+1}' for i in range(6)]
                  + [f'target end-effector {axis} (m)' for axis in 'xyz']
                  + [f'current robot joint {i+1}' for i in range(6)]
                  + [f'current end-effector {axis} (m)' for axis in 'xyz']
                  + [f'human arm joint {i+1}' for i in range(3)]
                  + ['mass index', 'trajectory index'])
        counts = np.zeros(23, dtype=int)
        minima = np.full(23, np.inf)
        maxima = np.full(23, -np.inf)
        samples = []
        nonfinite = []
        checked = 0
        cases = []
        with (out / 'environment.log').open('w', buffering=1) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            env = gym.make(report['environment'], render_mode=None)
            base = env.unwrapped
            source = Path(inspect.getfile(type(base)))
            report['environment_source'] = str(source)
            report['environment_source_sha256_before'] = hashlib.sha256(source.read_bytes()).hexdigest()
            low = env.observation_space.low
            high = env.observation_space.high
            if low.shape != (23,):
                raise ValueError(f'Expected 23 observation entries, found {low.shape}.')

            def record(obs, case, step):
                nonlocal checked, minima, maxima
                obs = np.asarray(obs)
                if obs.shape != (23,):
                    raise ValueError(f'Unexpected observation shape: {obs.shape}')
                checked += 1
                finite = np.isfinite(obs)
                if not finite.all():
                    nonfinite.append(dict(case=case, step=step,
                                          indices=np.flatnonzero(~finite).tolist()))
                minima = np.minimum(minima, np.where(finite, obs, np.inf))
                maxima = np.maximum(maxima, np.where(finite, obs, -np.inf))
                bad = np.flatnonzero((obs < low) | (obs > high))
                counts[bad] += 1
                for idx in bad:
                    if not any(item['index'] == int(idx) for item in samples):
                        samples.append(dict(index=int(idx), name=labels[idx], case=case,
                                            step=step, value=float(obs[idx]),
                                            lower=float(low[idx]), upper=float(high[idx])))

            for case, seed in enumerate(report['episode_seeds']):
                random.seed(seed)
                np.random.seed(seed)
                obs, _ = env.reset(seed=seed)
                record(obs, case, 0)
                row = dict(episode_seed=seed, mass_index=int(base.current_mass_idx),
                           trajectory_index=int(base.current_trajectory_idx))
                steps, terminated, truncated = 0, False, False
                for steps in range(1, report['max_steps_per_episode'] + 1):
                    action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
                    obs, _, terminated, truncated, _ = env.step(action)
                    record(obs, case, steps)
                    if terminated or truncated:
                        break
                row.update(steps=steps, terminated=bool(terminated), truncated=bool(truncated))
                cases.append(row)

            # Does reset(seed=123) fully determine the mass and trajectory?
            choices = []
            for python_seed in (0, 1):
                random.seed(python_seed)
                env.reset(seed=123)
                choices.append(dict(python_seed=python_seed, reset_seed=123,
                                    mass_index=int(base.current_mass_idx),
                                    trajectory_index=int(base.current_trajectory_idx)))
            pairs = [(item['mass_index'], item['trajectory_index']) for item in choices]

            # SB3 automatically calls reset() without an explicit seed at episode end.
            # Start both probes from identical Python/NumPy states and compare the
            # subsequent NumPy stream. The original reset(None) reseeds from entropy.
            streams = []
            for _ in range(2):
                random.seed(2026)
                np.random.seed(2026)
                env.reset()
                streams.append(np.random.random(3).tolist())
            report.update(episodes=cases, observation_samples_checked=checked,
                          observation_ranges=[dict(index=i, name=labels[i],
                              lower=float(low[i]), upper=float(high[i]),
                              observed_min=float(minima[i]) if np.isfinite(minima[i]) else None,
                              observed_max=float(maxima[i]) if np.isfinite(maxima[i]) else None,
                              outside_count=int(counts[i])) for i in range(23)],
                          first_outside_sample_per_entry=samples,
                          nonfinite_observations=nonfinite,
                          seed_checks=dict(same_reset_seed_with_different_python_states=choices,
                              exercise_changed_with_python_state=pairs[0] != pairs[1],
                              numpy_samples_after_unseeded_reset=streams,
                              numpy_streams_differ=not np.array_equal(streams[0], streams[1])),
                          limitations=['Zero actions cover only sampled states, not every reachable state.',
                                       'Seeding probes diagnose reset behaviour; they do not prove training determinism.'])
        report['status'] = 'completed'
        print(f'Checked {checked:,} observations across {len(cases)} zero-action episodes.', file=console)
        print('Observation entries outside their declared ranges:', file=console)
        if not samples:
            print('  None in this diagnostic.', file=console)
        for row in samples:
            print(f"  [{row['index']}] {row['name']}: {row['value']:.6f}; "
                  f"declared [{row['lower']:.3f}, {row['upper']:.3f}]", file=console)
        print(f"Exercise changes with Python random state despite the same reset seed: {pairs[0] != pairs[1]}", file=console)
        print(f"Unseeded reset produces different NumPy streams from identical starting seeds: {report['seed_checks']['numpy_streams_differ']}", file=console)
    except BaseException:
        report['status'] = 'failed'
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if env is not None:
            env.close()
        if source is not None:
            after = hashlib.sha256(source.read_bytes()).hexdigest()
            report['environment_source_sha256_after'] = after
            report['environment_source_unchanged'] = after == report['environment_source_sha256_before']
        report['finished'] = dt.datetime.now().astimezone().isoformat()
        report['wall_clock_seconds'] = time.perf_counter() - started
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f'Saved report and environment log: {out}', file=console, flush=True)
    print(f"Original environment source unchanged: {report['environment_source_unchanged']}", file=console)


if __name__ == '__main__':
    main()
