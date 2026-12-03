"""Plot a logged RehabBot learning check without running new training.

Save beside the learning-check script in coursework/, then run:
    python coursework/plot_rehabbot_learning.py

Uses the latest completed sac-learning-check-* run by default. Outputs a
PNG, a PDF, a checkpoint summary CSV and provenance JSON under coursework/figures/.
The line is the mean over evaluation episodes from ONE training run, not a
mean over independent training seeds. No across-seed confidence band is drawn.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Folder containing evaluations.csv and metadata.json')
    parser.add_argument('--out', type=Path, help='Output folder; defaults to coursework/figures/<run-id>')
    args = parser.parse_args()
    coursework = Path(__file__).resolve().parent
    run = args.run
    if run is None:
        candidates = []
        for folder in (coursework / 'runs').glob('sac-learning-check-*'):
            meta = folder / 'metadata.json'
            if meta.exists():
                data = json.loads(meta.read_text())
                if data.get('status') == 'completed':
                    candidates.append((data.get('finished', folder.name), folder))
        if not candidates:
            parser.error('No completed learning-check run found in coursework/runs/.')
        run = max(candidates)[1]
    run = run.resolve()
    metadata = json.loads((run / 'metadata.json').read_text())
    config = json.loads((run / 'config.json').read_text())
    raw = run / 'evaluations.csv'
    groups = defaultdict(list)
    with raw.open(newline='') as source:
        for row in csv.DictReader(source):
            groups[int(row['training_steps'])].append(row)
    if not groups:
        parser.error('The evaluation CSV contains no episodes.')
    summary = []
    for step, episodes in sorted(groups.items()):
        identifiers = [int(r['episode']) for r in episodes]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f'Duplicate episode identifiers at step {step}.')
        returns = np.asarray([float(r['return']) for r in episodes])
        if not np.all(np.isfinite(returns)):
            raise ValueError(f'Non-finite rewards at step {step}.')
        successes = sum(int(r['success']) for r in episodes)
        summary.append(dict(training_steps=step, mean_return=float(returns.mean()),
                            sd_across_evaluation_episodes=float(returns.std(ddof=1)) if len(returns) > 1 else '',
                            successes=successes, evaluation_episodes=len(episodes),
                            completion_percent=100 * successes / len(episodes)))
    for logged in metadata.get('evaluations', []):
        matching = [s for s in summary if s['training_steps'] == logged['training_steps']]
        if matching and not np.isclose(matching[0]['mean_return'], logged['mean_return'], rtol=1e-9, atol=1e-7):
            raise ValueError('Raw CSV and metadata means disagree; check the run records.')

    out = (args.out or coursework / 'figures' / run.name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    xs = np.array([s['training_steps'] / 1000 for s in summary])
    ys = np.array([s['mean_return'] for s in summary])
    completion = [s['completion_percent'] for s in summary]
    sizes = sorted({s['evaluation_episodes'] for s in summary})
    n = str(sizes[0]) if len(sizes) == 1 else str(sizes)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1.25]})
    fig.suptitle('RehabBot: right-arm SAC learning check', x=0.12, ha='left',
                 fontsize=15, fontweight='bold')
    fig.text(0.12, 0.91, f"One training seed ({config['seed']}); {n} evaluation episodes per checkpoint",
             fontsize=10, color='#475569')
    axes[0].plot(xs, ys, color='#2563eb', marker='o', markersize=4, linewidth=2)
    axes[0].axhline(ys[0], color='#94a3b8', linestyle='--', linewidth=1,
                   label='Before training')
    axes[0].set_ylabel('Mean evaluation return\n(higher is better)')
    axes[0].legend(loc='lower right', frameon=False, fontsize=9)
    axes[0].grid(alpha=0.18)
    axes[0].annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(-5, 10),
                     textcoords='offset points', ha='right', color='#1d4ed8', fontweight='bold')
    axes[1].plot(xs, completion, color='#0f766e', marker='o', markersize=3, linewidth=1.5)
    axes[1].set_ylim(-5, 105)
    axes[1].set_yticks([0, 50, 100])
    axes[1].set_ylabel('Full sequences\ncompleted (%)')
    axes[1].set_xlabel('Training steps (thousands)')
    axes[1].grid(alpha=0.18)
    axes[1].set_xlim(xs[0] - 2, xs[-1] + 2)
    fig.text(0.12, 0.015, 'Intermediate check; not a completed reproduction. '
             'No variability across training seeds has been measured.', fontsize=8, color='#475569')
    fig.tight_layout(rect=(0, 0.04, 1, 0.89))
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'learning_check.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    with (out / 'checkpoint_summary.csv').open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    provenance = dict(run_id=run.name, raw_csv_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                      training_seed=config['seed'], evaluation_rows=sum(map(len, groups.values())),
                      max_training_steps=summary[-1]['training_steps'],
                      statistics='Mean over evaluation episodes from a single training run. No seed confidence interval.',
                      experiment_config=config, original_run_git_commit=metadata.get('git_commit'),
                      plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'plot_provenance.json').write_text(json.dumps(provenance, indent=2))
    print(f'Run: {run.name}')
    print(f"Reward: {ys[0]:.2f} before training -> {ys[-1]:.2f} after {summary[-1]['training_steps']:,} steps")
    print(f"Final full-sequence completion: {summary[-1]['successes']}/{summary[-1]['evaluation_episodes']}")
    print(f'Figures and summaries: {out}')


if __name__ == '__main__':
    main()
