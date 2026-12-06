#!/usr/bin/env python3
"""Audit/plot the five saved SAC runs, or display one saved policy. No training.

Place in ~/projects/rehabbot/coursework/ and run from the repository root:
    python coursework/finish_rehabbot_reproduction.py
    python coursework/finish_rehabbot_reproduction.py --view-seed 0
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time

SEEDS = (0, 10, 50, 100, 200)
ENV_HASH = '78638e0facc17df6f57b5d6a63269cff180ef38c9bb19218fbd0d0840040a95a'
PROTOCOL = 'rehabbot-sac-right-arm-original-reset-v1'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover(coursework):
    chosen, excluded = {}, []
    for folder in sorted((coursework / 'runs').glob('sac-original-baseline-seed*')):
        cfg = json.loads((folder / 'config.json').read_text())
        meta = json.loads((folder / 'metadata.json').read_text())
        seed = int(cfg['seed'])
        if seed not in SEEDS:
            continue
        if meta.get('status') != 'completed' or meta.get('actual_training_steps') != 1000000:
            excluded.append(dict(run_id=folder.name, seed=seed,
                recorded_status=meta.get('status'),
                reason='Incomplete record; a recorded running status may be stale after shutdown.'))
            continue
        if seed in chosen:
            raise ValueError(f'Multiple completed runs for seed {seed}; select explicitly before analysis.')
        if cfg.get('protocol') != PROTOCOL or meta.get('original_files_unchanged') is not True:
            raise ValueError(f'Unexpected protocol or original-source check: {folder.name}')
        chosen[seed] = (folder, cfg, meta)
    missing = set(SEEDS) - chosen.keys()
    if missing:
        raise ValueError(f'Missing completed 1M-step seeds: {sorted(missing)}')
    compare = ('environment', 'algorithm', 'policy', 'network', 'params', 'steps',
               'eval_every', 'evaluation_episodes', 'evaluation_deterministic',
               'device', 'torch_threads', 'seeding_correction')
    reference = chosen[0][1]
    for seed, (_, cfg, _) in chosen.items():
        if any(cfg.get(k) != reference.get(k) for k in compare):
            raise ValueError(f'Configuration mismatch for seed {seed}')
    return chosen, excluded


def read_evaluations(folder, meta):
    blocks = collections.defaultdict(list)
    with (folder / 'evaluations.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            step = int(row['training_steps'])
            reward = float(row['return'])
            targets = int(row['targets_reached'])
            success = int(row['success'])
            if not math.isfinite(reward) or success not in (0, 1) or not 0 <= targets <= 10:
                raise ValueError(f'Invalid evaluation values in {folder.name}')
            if int(row['targets_total']) != 10 or (success and targets != 10):
                raise ValueError(f'Inconsistent target counts in {folder.name}')
            blocks[step].append((int(row['episode']), reward, success, targets))
    expected = list(range(10000, 1000001, 10000))
    if sorted(blocks) != expected:
        raise ValueError(f'Incomplete evaluation checkpoints in {folder.name}')
    recorded = {int(r['training_steps']): r for r in meta['evaluations']}
    if sorted(recorded) != expected:
        raise ValueError(f'Incomplete metadata checkpoints in {folder.name}')
    result = []
    for step in expected:
        rows = blocks[step]
        if len(rows) != 50 or {r[0] for r in rows} != set(range(50)):
            raise ValueError(f'Expected 50 distinct episodes at {step}: {folder.name}')
        mean_return = statistics.mean(r[1] for r in rows)
        successes = sum(r[2] for r in rows)
        targets = statistics.mean(r[3] for r in rows)
        stored = recorded[step]
        if not math.isclose(mean_return, stored['mean_return'], abs_tol=1e-7):
            raise ValueError(f'CSV/metadata return mismatch: {folder.name}, step {step}')
        if successes != stored['successful_episodes'] or not math.isclose(
                targets, stored['mean_targets_reached'], abs_tol=1e-7):
            raise ValueError(f'CSV/metadata success/target mismatch: {folder.name}, step {step}')
        result.append(dict(training_steps=step, mean_return=mean_return,
            completed_sequences=successes, evaluation_episodes=50,
            completion_percent=100 * successes / 50, mean_targets_reached=targets))
    return result


def checkpoint_inventory(meta):
    records = meta.get('checkpoints', [])
    steps = [int(r['training_steps']) for r in records]
    if steps != list(range(100000, 1000001, 100000)):
        raise ValueError(f'Unexpected saved checkpoint list: {meta["run_id"]}')
    final = records[-1]
    if not final.get('final') or not final.get('replay_buffer'):
        raise ValueError(f'Missing final model/buffer record: {meta["run_id"]}')
    paths = [Path(r['model']).expanduser() for r in records]
    paths.append(Path(final['replay_buffer']).expanduser())
    return dict(model_count=10, missing_files=[str(p) for p in paths if not p.is_file()])


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_summary(coursework, chosen, excluded):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = coursework / 'figures' / ('sac-five-seed-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    curves, final_rows, inventory, sources = {}, [], {}, {}
    for seed, (folder, cfg, meta) in chosen.items():
        curves[seed] = read_evaluations(folder, meta)
        inventory[str(seed)] = checkpoint_inventory(meta)
        last = curves[seed][-1]
        final_rows.append(dict(seed=seed, run_id=folder.name, **last,
            training_hours=meta['main_training_seconds'] / 3600,
            evaluation_minutes=meta['evaluation_seconds'] / 60))
        sources[str(seed)] = {name: sha256(folder / name)
            for name in ('config.json', 'metadata.json', 'evaluations.csv')}
    grid = np.array([r['training_steps'] for r in curves[0]])
    measures = [('mean_return', 'Mean evaluation return'),
                ('completion_percent', 'Full-sequence completion (%)'),
                ('mean_targets_reached', 'Mean targets reached / 10')]
    aggregated = [dict(training_steps=int(step)) for step in grid]
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax, (key, label) in zip(axes, measures):
        values = np.array([[r[key] for r in curves[s]] for s in SEEDS])
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        for seed, line in zip(SEEDS, values):
            ax.plot(grid, line, lw=0.8, alpha=0.3, label=f'Seed {seed}')
        ax.plot(grid, mean, color='#d97706', lw=2.2, label='Five-seed mean')
        ax.fill_between(grid, mean-sd, mean+sd, color='#d97706', alpha=0.18,
                        label='+/- 1 SD across training seeds')
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        for row, m, d in zip(aggregated, mean, sd):
            row[key + '_mean'] = float(m)
            row[key + '_sd_across_seeds'] = float(d)
    axes[0].legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel('Training environment steps')
    fig.suptitle('RehabBot right-arm SAC: five training seeds')
    fig.text(0.5, 0.012, '50 stochastic evaluation episodes per seed/checkpoint; raw means, no smoothing.\n'
             'SD band describes between-seed variation, not a confidence interval. SAC component only.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    out.mkdir(parents=True)
    for extension in ('png', 'pdf'):
        fig.savefig(out / ('sac_five_seed.' + extension), dpi=180)
    plt.close(fig)
    write_csv(out / 'final_seed_results.csv', final_rows)
    write_csv(out / 'checkpoint_summary.csv', aggregated)
    manifest = dict(training_seeds=list(SEEDS),
        included_runs={str(s): f.name for s, (f, _, _) in chosen.items()},
        excluded_incomplete_runs=excluded, source_sha256=sources,
        local_checkpoint_inventory=inventory,
        plot_script_sha256=sha256(Path(__file__).resolve()),
        band='sample SD across five per-policy episode means; not a confidence interval',
        smoothing='none', limitation='Original resets retained; numerical seed labels do not guarantee exact reruns.')
    (out / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'analysis_script.py').write_bytes(Path(__file__).read_bytes())
    print('Audited 5 completed policies, each with 100 checkpoints x 50 evaluation episodes.')
    for row in final_rows:
        print(f"Seed {row['seed']:3}: return {row['mean_return']:8.2f}; "
              f"completion {row['completed_sequences']}/50; targets {row['mean_targets_reached']:.2f}/10")
    print(f"Five-seed final mean return: {aggregated[-1]['mean_return_mean']:.2f}")
    print(f"Five-seed final mean completion: {aggregated[-1]['completion_percent_mean']:.1f}%")
    print(f"Five-seed final mean targets: {aggregated[-1]['mean_targets_reached_mean']:.2f}/10")
    missing = [p for item in inventory.values() for p in item['missing_files']]
    if missing:
        print('WARNING: some recorded model/buffer paths are missing on this computer; see the manifest.')
    else:
        print('All 50 saved model checkpoints and all 5 final replay buffers exist locally.')
    print(f'Files: {out}')
    print('Open that folder in VS Code, or cd into it and run: explorer.exe .')


def close_and_wait_for_viewer(env, viewer_threads):
    """Keep model/data alive until this viewer's Python workers have exited.

    MuJoCo 3.2.7 launches a daemon render thread on Linux. close() requests
    exit; joining its workers prevents GLFW/Python teardown racing cleanup.
    """
    env.close()
    for worker in viewer_threads:
        worker.join()


def show_policy(chosen, seed, episodes, fps, deterministic):
    import gymnasium as gym
    import torch
    from stable_baselines3 import SAC
    import rehabbot  # Registers the environment.
    folder, _, meta = chosen[seed]
    checkpoint = next(r for r in meta['checkpoints'] if r.get('final'))
    path = Path(checkpoint['model']).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'Saved model is missing: {path}')
    torch.set_num_threads(1)
    model = SAC.load(str(path), device='cpu')
    # Model loading is complete before identifying threads started by the GUI.
    threads_before = set(threading.enumerate())
    env = gym.make('rehabbot/rehab-reach-v0', render_mode='human')
    viewer_threads = [worker for worker in threading.enumerate()
                      if worker not in threads_before
                      and worker is not threading.current_thread()]
    print(f'Viewing YOUR saved seed {seed} policy: {folder.name}; no training.')
    print('Close the MuJoCo window or press Ctrl+C in the terminal to stop.')
    print(f'Stochastic actions: {not deterministic}. This display is not an extra benchmark result.')
    try:
        for episode in range(episodes):
            obs, _ = env.reset()
            base = env.unwrapped
            print(f'Episode {episode+1}: exercise e={base.current_trajectory_idx}, mass category l={base.current_mass_idx}')
            total = 0.0
            while base.viewer.is_running():
                start = time.perf_counter()
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                env.render()
                time.sleep(max(0.0, 1.0/fps - (time.perf_counter()-start)))
                if terminated or truncated:
                    print(f'Attempt ended: completed={terminated}; return={total:.2f}')
                    break
            if not base.viewer.is_running():
                break
    finally:
        close_and_wait_for_viewer(env, viewer_threads)
    print('Viewer closed; display worker threads finished.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coursework-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--view-seed', type=int, choices=SEEDS)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args()
    if args.episodes < 1 or args.fps <= 0:
        parser.error('--episodes and --fps must be positive')
    coursework = args.coursework_dir.resolve()
    source = coursework.parent / 'rehabbot' / 'envs' / 'rehab_reach_v0.py'
    if not source.is_file() or sha256(source) != ENV_HASH:
        parser.error('Place this script in coursework/ of the original RehabBot checkout; source hash must match.')
    sys.path.insert(0, str(coursework.parent))
    chosen, excluded = discover(coursework)
    if args.view_seed is None:
        make_summary(coursework, chosen, excluded)
    else:
        show_policy(chosen, args.view_seed, args.episodes, args.fps, args.deterministic)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped viewing.')
