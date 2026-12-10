"""Balanced evaluation of saved six-command and three-command SAC policies.

Save in coursework/, beside rehabbot_sac_original_baseline.py and
rehabbot_sac_action_study.py, then run:
    python coursework/evaluate_rehabbot_action_pair.py --seed 0

Loads existing checkpoints only. No learn(), optimizer update, replay-buffer
load, model save or original-source edit. Defaults: final 1M checkpoints,
100 stochastic attempts per policy, ten per exercise/mass combination.
The same fixed case suite is used for every seed/checkpoint. These diagnostic
results are separate from original online evaluations and are not pooled into
the reproduction curve. One policy per condition cannot establish a seed-level
effect. A shared Torch seed does not give identical noise across action sizes.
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


PROTOCOL = 'rehabbot-balanced-action-evaluation-v1'
REPEATS = 10
FIELDS = ['condition', 'training_seed', 'checkpoint_steps', 'case_id',
    'exercise', 'mass_category', 'repeat', 'python_reset_seed', 'numpy_reset_seed',
    'torch_action_seed', 'initial_state_sha256', 'return', 'success',
    'targets_reached', 'targets_total', 'episode_steps', 'terminated', 'truncated',
    'simulation_seconds', 'final_joint_error', 'mass_0_kg', 'mass_1_kg', 'mass_2_kg']


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def normalize_assets(values):
    result = {}
    for name, value in values.items():
        parts = Path(name).parts
        start = next((i for i in range(len(parts)-1)
                      if parts[i:i+2] == ('rehabbot', 'envs')), None)
        if start is not None:
            result[str(Path(*parts[start:]))] = value
    return result


def make_suite():
    """Fixed before model evaluation; distinct seeds, all ten conditions."""
    selected = {(e, mass): [] for e in range(2) for mass in range(5)}
    for candidate in range(700000, 800000):
        rng = random.Random(candidate)
        key = (rng.randint(0, 1), rng.randint(0, 4))
        if len(selected[key]) < REPEATS:
            selected[key].append(candidate)
        if all(len(seeds) == REPEATS for seeds in selected.values()):
            break
    require(all(len(seeds) == REPEATS for seeds in selected.values()), 'Could not construct the complete case suite.')
    cases = []
    for (exercise, mass), seeds in sorted(selected.items()):
        for repeat, reset_seed in enumerate(seeds, 1):
            index = len(cases)
            cases.append(dict(case_id=f'e{exercise}-l{mass}-r{repeat:02}',
                exercise=exercise, mass_category=mass, repeat=repeat,
                python_reset_seed=reset_seed, numpy_reset_seed=400000000+index,
                torch_action_seed=800000000+index))
    return cases


def choose_run(coursework, prefix, seed, step, versions, originals, study, contribution=False):
    candidates = []
    for path in sorted((coursework / 'runs').glob(f'{prefix}{seed}-*/metadata.json')):
        meta = json.loads(path.read_text())
        if meta.get('status') != 'completed' or meta.get('actual_training_steps') != 1000000:
            continue
        config = json.loads((path.parent / 'config.json').read_text())
        if config.get('seed') == seed:
            candidates.append((path, meta, config))
    require(len(candidates) == 1,
            f'Expected exactly one completed 1M-step {"contribution" if contribution else "baseline"} '
            f'run for seed {seed}; found {len(candidates)}. No evaluation started.')
    path, meta, config = candidates[0]
    require(meta.get('original_files_unchanged') is True, f'Original-source check missing in {path.parent.name}.')
    require(meta.get('versions') == versions, f'Package versions differ from {path.parent.name}; keep the training environment unchanged.')
    require(normalize_assets(meta.get('original_file_hashes', {})) == originals,
            f'Original assets differ from {path.parent.name}.')
    require(config.get('params') == study.EXPECTED_PARAMS and config.get('network') == [256, 256],
            'Unexpected training settings; inspect before comparing.')
    if contribution:
        require(config.get('purpose') == 'contribution-main' and config.get('action_dimension') == 3,
                'Expected a main three-command policy, not a pilot.')
        require(meta.get('runner_sha256') == digest(Path(study.__file__)),
                'The contribution runner differs from the saved training snapshot; inspect its wrapper before evaluation.')
    saved = [row for row in meta.get('checkpoints', []) if row.get('training_steps') == step]
    require(len(saved) == 1, f'Missing or ambiguous {step:,}-step checkpoint record in {path.parent.name}.')
    recorded_path = Path(saved[0]['model']).expanduser()
    fallback = Path.home() / 'rehabbot-checkpoints' / path.parent.name / f'model_step_{step}.zip'
    model_path = recorded_path if recorded_path.is_file() else fallback
    require(model_path.is_file(), f'Model file not found: {model_path}. No training will be started.')
    return dict(run_id=path.parent.name, metadata=str(path), config=str(path.parent / 'config.json'),
                metadata_sha256=digest(path), config_sha256=digest(path.parent / 'config.json'),
                model=str(model_path.resolve()), model_sha256=digest(model_path))


def tensor_fingerprint(values):
    import numpy as np
    h = hashlib.sha256()
    for name, value in values:
        array = np.asarray(value)
        h.update(name.encode() + str(array.shape).encode() + str(array.dtype).encode())
        h.update(array.tobytes(order='C'))
    return h.hexdigest()


def policy_fingerprint(model):
    values = [(name, tensor.detach().cpu().numpy()) for name, tensor in model.policy.state_dict().items()]
    if model.log_ent_coef is not None:
        values.append(('log_ent_coef', model.log_ent_coef.detach().cpu().numpy()))
    return tensor_fingerprint(values)


def run_episode(model, condition, case, seed, step, baseline, wrapper, source):
    import numpy as np
    import torch
    env = baseline.make_env()
    if condition == 'three-command':
        env = wrapper(env)
    try:
        require(Path(inspect.getfile(type(env.unwrapped))).resolve() == source.resolve(),
                'Imported a different RehabBot checkout.')
        require(env.action_space.shape == model.action_space.shape, 'Saved policy/action-space mismatch.')
        np.testing.assert_array_equal(env.action_space.low, model.action_space.low)
        np.testing.assert_array_equal(env.action_space.high, model.action_space.high)
        # Controlled evaluation only. Training reset behaviour was not edited.
        random.seed(case['python_reset_seed'])
        obs, _ = env.reset(seed=case['numpy_reset_seed'])
        torch.manual_seed(case['torch_action_seed'])
        base = env.unwrapped
        require((int(base.current_trajectory_idx), int(base.current_mass_idx)) ==
                (case['exercise'], case['mass_category']), 'The reset did not select the requested case.')
        require(len(base.target_pos) == 10 and obs.shape == (23,), 'Unexpected task or observation dimensions.')
        initial = [('observation', obs), ('body_mass', base.model.body_mass), ('targets', base.target_pos)]
        initial += [(name, np.asarray(getattr(base.data, name))) for name in
                    ['qpos', 'qvel', 'ctrl', 'act', 'qacc', 'qacc_warmstart', 'xpos', 'time']]
        require(all(bool(np.isfinite(value).all()) for _, value in initial), 'Non-finite initial simulation state.')
        fingerprint = tensor_fingerprint(initial)
        masses = base.model.body_mass[11:14].copy()
        start = float(base.data.time)
        total = 0.0
        terminated = truncated = False
        with torch.inference_mode():
            for count in range(1, 1001):
                action, _ = model.predict(obs, deterministic=False)
                require(env.action_space.contains(action) and bool(np.isfinite(action).all()), 'Invalid policy action.')
                obs, reward, terminated, truncated, _ = env.step(action)
                require(bool(np.isfinite(obs).all()) and bool(np.isfinite(reward)), 'Non-finite observation or reward.')
                total += float(reward)
                if terminated or truncated:
                    break
        require(bool(terminated or truncated), 'Registered 1,000-step episode limit was not applied.')
        require((int(base.current_trajectory_idx), int(base.current_mass_idx)) ==
                (case['exercise'], case['mass_category']), 'Task conditions changed inside an episode.')
        targets = 10 if terminated else int(base.current_target_idx)
        return dict(condition=condition, training_seed=seed, checkpoint_steps=step, **case,
            initial_state_sha256=fingerprint, **{'return': total}, success=int(terminated),
            targets_reached=targets, targets_total=10, episode_steps=count,
            terminated=int(terminated), truncated=int(truncated),
            simulation_seconds=float(base.data.time)-start,
            final_joint_error=float(np.linalg.norm(base.target_pos[base.current_target_idx][:3]-obs[9:12])),
            mass_0_kg=float(masses[0]), mass_1_kg=float(masses[1]), mass_2_kg=float(masses[2]))
    finally:
        env.close()


def summarize(rows):
    import numpy as np
    return dict(attempts=len(rows), completions=sum(row['success'] for row in rows),
        completion_percent=100.0*float(np.mean([row['success'] for row in rows])),
        mean_return=float(np.mean([row['return'] for row in rows])),
        sd_return_across_attempts=float(np.std([row['return'] for row in rows], ddof=1)),
        mean_targets=float(np.mean([row['targets_reached'] for row in rows])),
        mean_episode_steps=float(np.mean([row['episode_steps'] for row in rows])))


def write_csv(path, rows):
    require(bool(rows), 'Cannot save an empty result table.')
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_analysis(out, rows, seed, step):
    conditions = ['six-command', 'three-command']
    require(len(rows) == 200, 'Expected 200 total evaluation attempts.')
    require(all(r['training_seed'] == seed and r['checkpoint_steps'] == step for r in rows),
            'Mixed seed or checkpoint data in the evaluation table.')
    summary = []
    strata = []
    indexed = {}
    for condition in conditions:
        policy_rows = [r for r in rows if r['condition'] == condition]
        require(len(policy_rows) == 100, 'Expected 100 attempts per policy.')
        summary.append(dict(condition=condition, training_seed=seed, checkpoint_steps=step, **summarize(policy_rows)))
        for exercise in range(2):
            for mass in range(5):
                group = [r for r in policy_rows if r['exercise'] == exercise and r['mass_category'] == mass]
                require(len(group) == REPEATS, 'Unbalanced evaluation data.')
                strata.append(dict(condition=condition, exercise=exercise, mass_category=mass, **summarize(group)))
        indexed[condition] = {r['case_id']: r for r in policy_rows}
        require(len(indexed[condition]) == 100, 'Duplicate case identifiers.')
    differences = []
    for case_id, six in indexed['six-command'].items():
        three = indexed['three-command'][case_id]
        require(six['initial_state_sha256'] == three['initial_state_sha256'],
                f'Models did not start from an identical physical state: {case_id}')
        differences.append(dict(case_id=case_id, exercise=six['exercise'], mass_category=six['mass_category'],
            repeat=six['repeat'], return_difference=three['return']-six['return'],
            success_difference=three['success']-six['success'],
            targets_difference=three['targets_reached']-six['targets_reached']))
    write_csv(out / 'overall_summary.csv', summary)
    write_csv(out / 'per_condition.csv', strata)
    write_csv(out / 'matched_case_differences.csv', differences)
    write_json(out / 'summary.json', dict(training_seed=seed, checkpoint_steps=step,
        results=summary, matched_initial_states=True,
        completion_difference_percentage_points=summary[1]['completion_percent']-summary[0]['completion_percent'],
        independent_trained_policies_per_condition=1,
        note='Episode replicates do not increase the number of independent training seeds. No seed-level confidence interval or superiority claim is computed.'))
    report = [f'# Balanced saved-policy comparison: training seed {seed}', '',
        f'Checkpoint: {step:,} training steps. No training performed.', '',
        '| Policy | Completion | Mean targets / 10 | Mean original return |',
        '| --- | --- | --- | --- |']
    for row in summary:
        report.append(f'| {row["condition"]} | {row["completions"]}/100 ({row["completion_percent"]:.1f}%) '
                      f'| {row["mean_targets"]:.2f} | {row["mean_return"]:.2f} |')
    difference = summary[1]['completion_percent']-summary[0]['completion_percent']
    report += ['', f'Three-command minus six-command completion: {difference:+.1f} percentage points.', '',
        'Each policy received ten stochastic attempts for each of the same ten exercise/mass combinations. '
        'Initial physical-state hashes matched for all 100 cases. Python task-selection seeds, NumPy reset '
        'seeds and Torch action-sampling seeds are recorded. Equal seed identifiers do not imply identical '
        'Gaussian action noise across networks with different action dimensions.', '',
        'The evaluation controls randomness outside the unchanged environment. It does not repair, repeat '
        'or alter either training run. These attempts use the existing task family; they are not evidence '
        'of generalisation to unseen trajectories or clinical conditions.', '',
        'One independently trained policy per condition: this is a diagnostic comparison. Complete the '
        'planned other seeds under unchanged settings before making an overall condition-level claim. '
        'The reported return standard deviation in the CSV is across evaluation attempts, not training seeds. '
        'The existing online training curves retain their original results.', '',
        'See episodes.csv for raw outcomes, per_condition.csv for exercise/mass breakdowns, case_suite.json '
        'for the fixed evaluation design, and metadata.json for model hashes and no-update checks.']
    (out / 'comparison_report.md').write_text('\n'.join(report) + '\n')
    return summary


def plot_results(out, summary, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels, colors = ['6 commands', '3 commands'], ['#2563eb', '#ea580c']
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, metric, title, limit in zip(axes,
            ['completion_percent', 'mean_targets', 'mean_return'],
            ['Full completion (%)', 'Mean targets / 10', 'Mean original return'],
            [(0, 100), (0, 10), None]):
        values = [r[metric] for r in summary]
        ax.bar(labels, values, color=colors, width=0.6)
        ax.set_title(title, fontsize=10)
        if limit:
            ax.set_ylim(*limit)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.annotate(f'{value:.2f}', (i, value), xytext=(0, 4 if value >= 0 else -12),
                        textcoords='offset points', ha='center', fontsize=9)
        ax.margins(y=0.2)
    fig.suptitle(f'Saved SAC policies: training seed {seed}, balanced evaluation')
    fig.text(0.5, 0.02, '100 attempts per policy; one trained policy per condition. No across-seed uncertainty estimate.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    for suffix in ['png', 'pdf']:
        fig.savefig(out / f'balanced_comparison.{suffix}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[0, 10, 50, 100, 200], default=0)
    parser.add_argument('--checkpoint', type=int, choices=list(range(100000, 1000001, 100000)), default=1000000)
    args = parser.parse_args()
    coursework = Path(__file__).resolve().parent
    repo = coursework.parent
    source = repo / 'rehabbot' / 'envs' / 'rehab_reach_v0.py'
    require(source.is_file(), 'Save this file in ~/projects/rehabbot/coursework/.')
    import rehabbot_sac_original_baseline as baseline
    import rehabbot_sac_action_study as study
    require(digest(source) == study.EXPECTED_SOURCE, 'Author environment source differs; no evaluation started.')
    versions = {name: importlib.metadata.version(name) for name in study.PACKAGES}
    originals = study.assets(repo)
    selected = [choose_run(coursework, 'sac-original-baseline-seed', args.seed, args.checkpoint,
                          versions, originals, study),
                choose_run(coursework, 'sac-three-action-seed', args.seed, args.checkpoint,
                          versions, originals, study, contribution=True)]
    cases = make_suite()
    suite = dict(protocol=PROTOCOL, repeats_per_exercise_mass=REPEATS, episodes_per_policy=100,
        action_selection='stochastic: deterministic=False', fresh_environment_per_attempt=True,
        observation_clipping=False, source_sha256=digest(source), cases=cases,
        note='Same case seeds for both policies; different dimensions need not consume identical action noise.')
    suite_hash = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
    out = coursework / 'runs' / f'action-balanced-evaluation-seed{args.seed}-step{args.checkpoint}-{dt.datetime.now():%Y%m%d-%H%M%S-%f}'
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'case_suite.json', suite)
    (out / 'evaluator_snapshot.py').write_bytes(Path(__file__).read_bytes())
    for helper in [baseline, study]:
        (out / ('snapshot_' + Path(helper.__file__).name)).write_bytes(Path(helper.__file__).read_bytes())
    meta = dict(status='starting', protocol=PROTOCOL, training_performed=False,
        started=dt.datetime.now().astimezone().isoformat(), python=sys.version, platform=platform.platform(),
        versions=versions, training_seed=args.seed, checkpoint_steps=args.checkpoint,
        cases_per_policy=100, independent_trained_policies_per_condition=1,
        evaluator_sha256=digest(Path(__file__)), suite_sha256=suite_hash, models=selected,
        original_file_hashes=originals, policy_checks=[], completed_attempts=0)
    proc = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True, capture_output=True)
    meta['git_commit'] = proc.stdout.strip() if proc.returncode == 0 else None
    write_json(out / 'metadata.json', meta)
    console = sys.stdout
    started = time.perf_counter()
    rows = []
    print('Evaluation only: two saved policies, 100 balanced attempts each. No training.', flush=True)
    print(f'Records: {out}', flush=True)
    try:
        with (out / 'environment.log').open('w', buffering=1) as log, \
                (out / 'episodes.csv').open('w', newline='', buffering=1) as handle, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            import torch
            import rehabbot  # noqa: F401
            from stable_baselines3 import SAC
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            wrapper = study.make_wrapper_class()
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            meta['status'] = 'running'
            write_json(out / 'metadata.json', meta)
            for condition, dimension, record in zip(['six-command', 'three-command'], [6, 3], selected):
                print(f'Loading {condition} policy: {record["run_id"]}', file=console, flush=True)
                model = SAC.load(record['model'], device='cpu')
                check = dict(condition=condition, architecture=study.architecture(model, dimension),
                    parameter_sha256_before=policy_fingerprint(model),
                    training_steps_before=int(model.num_timesteps), gradient_updates_before=int(model._n_updates))
                require(check['training_steps_before'] == args.checkpoint, 'Saved model timestep count does not match the requested checkpoint.')
                model.policy.set_training_mode(False)
                policy_rows = []
                for index, case in enumerate(cases, 1):
                    row = run_episode(model, condition, case, args.seed, args.checkpoint,
                                      baseline, wrapper, source)
                    writer.writerow(row)
                    handle.flush()
                    rows.append(row)
                    policy_rows.append(row)
                    meta['completed_attempts'] = len(rows)
                    if index % REPEATS == 0:
                        part = summarize(policy_rows[-REPEATS:])
                        print(f'{condition}: {index}/100; exercise {case["exercise"]}, mass {case["mass_category"]}: '
                              f'{part["completions"]}/10 completed; targets {part["mean_targets"]:.2f}/10', file=console, flush=True)
                        write_json(out / 'metadata.json', meta)
                check.update(parameter_sha256_after=policy_fingerprint(model),
                    training_steps_after=int(model.num_timesteps), gradient_updates_after=int(model._n_updates),
                    checkpoint_file_unchanged=digest(Path(record['model'])) == record['model_sha256'])
                require(check['parameter_sha256_before'] == check['parameter_sha256_after']
                        and check['training_steps_before'] == check['training_steps_after']
                        and check['gradient_updates_before'] == check['gradient_updates_after']
                        and check['checkpoint_file_unchanged'], 'Unexpected model change during evaluation.')
                check['no_updates_verified'] = True
                meta['policy_checks'].append(check)
                write_json(out / 'metadata.json', meta)
                del model
                gc.collect()
            summary = save_analysis(out, rows, args.seed, args.checkpoint)
            meta['matched_initial_states'] = True
            try:
                plot_results(out, summary, args.seed)
                meta['plot_status'] = 'completed'
            except Exception:
                (out / 'plot_error.txt').write_text(traceback.format_exc())
                meta['plot_status'] = 'failed; CSV data and report saved'
            meta['status'] = 'completed'
        print('\nBalanced saved-policy comparison:', file=console, flush=True)
        for row in summary:
            print(f'{row["condition"]}: completion {row["completions"]}/100; '
                  f'mean targets {row["mean_targets"]:.2f}/10; mean return {row["mean_return"]:.2f}', file=console, flush=True)
        print(f'Three minus six: {summary[1]["completion_percent"]-summary[0]["completion_percent"]:+.1f} percentage points.', file=console, flush=True)
        print('One trained policy per condition; keep all results and complete the other planned seeds.', file=console, flush=True)
    except BaseException as exc:
        meta['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        meta.update(finished=dt.datetime.now().astimezone().isoformat(),
                    wall_clock_seconds=time.perf_counter()-started,
                    original_files_unchanged=study.assets(repo) == originals)
        if not meta['original_files_unchanged']:
            meta['status'] = 'failed'
        write_json(out / 'metadata.json', meta)
        print(f'Status: {meta["status"]}. Evaluation took {meta["wall_clock_seconds"]/60:.1f} minutes.', file=console, flush=True)
        print(f'Records and plot: {out}', file=console, flush=True)
    require(meta['status'] == 'completed', 'Evaluation did not complete successfully; inspect the saved error/report.')


if __name__ == '__main__':
    main()
