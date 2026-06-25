"""Notebook boilerplate for 10c2_chronological.ipynb (and DT-vanilla siblings).

Presentation/UI/infra helpers offloaded from the notebook to keep it readable:
  panel()                       — stackable HTML status cards
  aggregate_across_seeds()      — per-seed parquet → summary tables
  plot_*                        — training/acq/probe/perf-profile figures
  plot_path_replay / attention  — DT diagnostics
  plot_attention_* (richer)     — streams, horizon, full matrix, R/s/a flow
  build_playback_ui()           — ipywidgets session-playback viewer

All run-specific state (RUN_ROOT, FIGURES_DIR, K, subject metadata, the make_dt /
run_dt_episode callables) is injected once from the notebook via configure(); the
plotting functions then read it as module globals, so their bodies match the notebook.
"""
from __future__ import annotations
from pathlib import Path
import html as _html
import numpy as np
import pandas as pd
import torch
from IPython.display import display, HTML

# ── Run-specific state, populated by configure() ─────────────────────────
RUN_ROOT = None
FIGURES_DIR = None
K = None
ACQ_PASS_COMPLETED_TRIALS = None
ACQ_INFERENCE_TRIALS = None
_SUBJECT_META = None
_trained_goal_for_subject = None
make_dt = None
run_dt_episode = None


def configure(*, run_root, figures_dir=None, K=None,
              acq_pass_completed_trials=None, acq_inference_trials=None,
              subject_meta=None, trained_goal_fn=None,
              make_dt=None, run_dt_episode=None):
    """Wire notebook state into this module. Call once after the inference-helper
    cell, before any plotting / viewer call."""
    g = globals()
    g['RUN_ROOT'] = Path(run_root)
    g['FIGURES_DIR'] = Path(figures_dir) if figures_dir is not None else Path(run_root) / 'figures'
    g['FIGURES_DIR'].mkdir(parents=True, exist_ok=True)
    g['K'] = K
    g['ACQ_PASS_COMPLETED_TRIALS'] = acq_pass_completed_trials
    g['ACQ_INFERENCE_TRIALS'] = acq_inference_trials
    g['_SUBJECT_META'] = subject_meta
    g['_trained_goal_for_subject'] = trained_goal_fn
    g['make_dt'] = make_dt
    g['run_dt_episode'] = run_dt_episode


# ==========================================================================
# panel — stackable HTML status cards
# ==========================================================================
# ── Stackable output panel helper ────────────────────────────────────────
_PANEL_CSS_INJECTED = False
def panel(title: str, rows, *, kind: str = 'info') -> None:
    """Render a stackable HTML card.

    rows: list of (label, value) tuples OR a single HTML string for body content.
    kind: 'info' | 'ok' | 'warn' | 'err' — colours the title bar.
    """
    global _PANEL_CSS_INJECTED
    if not _PANEL_CSS_INJECTED:
        display(HTML("""
        <style>
        .nbpanel { border:1px solid #d0d7de; border-radius:6px; margin:6px 0;
                   font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
                   font-size:12px; overflow:hidden; }
        .nbpanel-title { padding:5px 10px; font-weight:600; color:#fff;
                         font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
        .nbpanel-info { background:#0969da; }
        .nbpanel-ok   { background:#1a7f37; }
        .nbpanel-warn { background:#9a6700; }
        .nbpanel-err  { background:#cf222e; }
        .nbpanel-body { padding:8px 10px; background:#f6f8fa; }
        .nbpanel-body table { border-collapse:collapse; width:100%; }
        .nbpanel-body td { padding:2px 8px 2px 0; vertical-align:top;
                           font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
        .nbpanel-body td.k { color:#57606a; white-space:nowrap; width:1%; }
        .nbpanel-body td.v { color:#1f2328; word-break:break-word; }
        </style>
        """))
        _PANEL_CSS_INJECTED = True

    if isinstance(rows, str):
        body = rows
    else:
        body = '<table>' + ''.join(
            f'<tr><td class="k">{_html.escape(str(k))}</td>'
            f'<td class="v">{_html.escape(str(v))}</td></tr>'
            for k, v in rows
        ) + '</table>'

    display(HTML(
        f'<div class="nbpanel">'
        f'<div class="nbpanel-title nbpanel-{kind}">{_html.escape(title)}</div>'
        f'<div class="nbpanel-body">{body}</div>'
        f'</div>'
    ))


# ==========================================================================
# aggregation
# ==========================================================================
def _iqm(values) -> float:
    """Interquartile mean: mean of values within [p25, p75]. Robust central statistic."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float('nan')
    q25, q75 = np.percentile(values, [25, 75])
    in_iqr = values[(values >= q25) & (values <= q75)]
    return float(in_iqr.mean()) if len(in_iqr) else float(values.mean())


def _safe_percentile(x, q: float) -> float:
    arr = np.asarray(x, dtype=float)
    return float(np.percentile(arr, q)) if len(arr) else float('nan')


def aggregate_across_seeds(run_root: Path | None = None) -> dict:
    """Aggregate per-seed parquets in run_root into per-unit summary tables.

    Writes:
      RUN_ROOT/probe_aggregate.parquet
      RUN_ROOT/acq_aggregate.parquet
      RUN_ROOT/training_aggregate.parquet

    Returns dict of the three DataFrames (None for any aggregate whose source files were missing).
    """
    if run_root is None:
        run_root = RUN_ROOT
    run_root = Path(run_root)
    print(f'=== aggregating across seeds in {run_root} ===')

    out = {'probe_aggregate': None, 'acq_aggregate': None, 'training_aggregate': None}

    # ── Probes ─────────────────────────────────────────────
    probes_paths = sorted(run_root.glob('*/seed_*/probes.parquet'))
    if probes_paths:
        all_probes = pd.concat([pd.read_parquet(p) for p in probes_paths], ignore_index=True)
        print(f'  loaded {len(probes_paths)} probes.parquet files → {len(all_probes):,} per-trial rows')

        # Per-seed metrics first
        per_seed = (all_probes
            .groupby(['unit_label', 'probe_session_type', 'trial_tag', 'temp_label', 'seed'])
            .agg(n_trials=('dt_completed', 'count'),
                 n_completed=('dt_completed', 'sum'),
                 median_steps=('dt_steps', 'median'))
            .reset_index())
        per_seed['rate'] = per_seed['n_completed'] / per_seed['n_trials']

        probe_agg = (per_seed
            .groupby(['unit_label', 'probe_session_type', 'trial_tag', 'temp_label'])
            .agg(
                n_seeds_contributing=('seed', 'nunique'),
                n_trials_total=('n_trials', 'sum'),
                n_completed_total=('n_completed', 'sum'),
                success_rate_iqm=('rate', _iqm),
                success_rate_p25=('rate', lambda x: _safe_percentile(x, 25)),
                success_rate_p50=('rate', lambda x: _safe_percentile(x, 50)),
                success_rate_p75=('rate', lambda x: _safe_percentile(x, 75)),
                median_steps_completed=('median_steps', lambda x: float(np.nanmedian(x))),
            )
            .reset_index())
        probe_agg['success_rate_pooled'] = probe_agg['n_completed_total'] / probe_agg['n_trials_total']
        probe_agg = probe_agg[[
            'unit_label', 'probe_session_type', 'trial_tag', 'temp_label',
            'n_seeds_contributing', 'n_trials_total', 'n_completed_total',
            'success_rate_pooled', 'success_rate_iqm',
            'success_rate_p25', 'success_rate_p50', 'success_rate_p75',
            'median_steps_completed',
        ]]
        probe_agg.to_parquet(run_root / 'probe_aggregate.parquet', index=False)
        print(f'  wrote probe_aggregate.parquet ({len(probe_agg)} rows)')
        out['probe_aggregate'] = probe_agg
    else:
        print('  no probes.parquet files found — skipping probe aggregation')

    # ── Acq ────────────────────────────────────────────────
    acq_paths = sorted(run_root.glob('*/seed_*/acq_inference.parquet'))
    if acq_paths:
        all_acq = pd.concat([pd.read_parquet(p) for p in acq_paths], ignore_index=True)
        print(f'  loaded {len(acq_paths)} acq_inference.parquet files → {len(all_acq):,} per-trial rows')

        per_seed = (all_acq
            .groupby(['unit_label', 'temp_label', 'seed'])
            .agg(n_trials=('dt_completed', 'count'),
                 n_completed=('dt_completed', 'sum'),
                 median_steps=('dt_steps', 'median'))
            .reset_index())
        per_seed['rate'] = per_seed['n_completed'] / per_seed['n_trials']

        # Per-seed: did this seed's BEST temp hit ACQ_PASS_COMPLETED_TRIALS?
        per_seed_max = (per_seed.groupby(['unit_label', 'seed'])['n_completed']
                        .max().reset_index().rename(columns={'n_completed': 'seed_max_completed'}))
        per_seed_max['seed_passed'] = per_seed_max['seed_max_completed'] >= ACQ_PASS_COMPLETED_TRIALS
        unit_pass = (per_seed_max.groupby('unit_label')['seed_passed'].mean().reset_index()
                     .rename(columns={'seed_passed': 'unit_pass_rate_across_seeds'}))

        acq_agg = (per_seed
            .groupby(['unit_label', 'temp_label'])
            .agg(
                n_seeds_contributing=('seed', 'nunique'),
                n_trials_total=('n_trials', 'sum'),
                n_completed_total=('n_completed', 'sum'),
                success_rate_iqm=('rate', _iqm),
                success_rate_p25=('rate', lambda x: _safe_percentile(x, 25)),
                success_rate_p50=('rate', lambda x: _safe_percentile(x, 50)),
                success_rate_p75=('rate', lambda x: _safe_percentile(x, 75)),
                median_steps_completed=('median_steps', lambda x: float(np.nanmedian(x))),
            )
            .reset_index())
        acq_agg['success_rate_pooled'] = acq_agg['n_completed_total'] / acq_agg['n_trials_total']
        acq_agg = acq_agg.merge(unit_pass, on='unit_label', how='left')
        acq_agg = acq_agg[[
            'unit_label', 'temp_label',
            'n_seeds_contributing', 'n_trials_total', 'n_completed_total',
            'success_rate_pooled', 'success_rate_iqm',
            'success_rate_p25', 'success_rate_p50', 'success_rate_p75',
            'median_steps_completed', 'unit_pass_rate_across_seeds',
        ]]
        acq_agg.to_parquet(run_root / 'acq_aggregate.parquet', index=False)
        print(f'  wrote acq_aggregate.parquet ({len(acq_agg)} rows)')
        out['acq_aggregate'] = acq_agg
    else:
        print('  no acq_inference.parquet files found — skipping acq aggregation')

    # ── Training (curves) ──────────────────────────────────
    curves_paths = sorted(run_root.glob('*/seed_*/curves.parquet'))
    if curves_paths:
        all_curves = pd.concat([pd.read_parquet(p) for p in curves_paths], ignore_index=True)
        print(f'  loaded {len(curves_paths)} curves.parquet files → {len(all_curves):,} per-epoch rows')

        # Per-seed best val_loss + epoch
        idx_best = all_curves.groupby(['unit_label', 'seed'])['val_loss'].idxmin()
        per_seed_best = (all_curves.loc[idx_best, ['unit_label', 'seed', 'epoch', 'val_loss', 'val_acc']]
                         .rename(columns={'epoch':'epoch_to_best',
                                          'val_loss':'best_val_loss',
                                          'val_acc':'best_val_acc'}))
        # Total seconds per seed
        seed_seconds = (all_curves.groupby(['unit_label', 'seed'])['epoch_sec'].sum().reset_index()
                        .rename(columns={'epoch_sec': 'total_train_sec'}))
        per_seed_best = per_seed_best.merge(seed_seconds, on=['unit_label', 'seed'])

        train_agg = (per_seed_best.groupby('unit_label')
            .agg(
                n_seeds=('seed', 'count'),
                best_val_loss_iqm=('best_val_loss', _iqm),
                best_val_loss_p25=('best_val_loss', lambda x: _safe_percentile(x, 25)),
                best_val_loss_p50=('best_val_loss', lambda x: _safe_percentile(x, 50)),
                best_val_loss_p75=('best_val_loss', lambda x: _safe_percentile(x, 75)),
                epoch_to_best_iqm=('epoch_to_best', _iqm),
                epoch_to_best_p25=('epoch_to_best', lambda x: _safe_percentile(x, 25)),
                epoch_to_best_p75=('epoch_to_best', lambda x: _safe_percentile(x, 75)),
                mean_seed_seconds=('total_train_sec', 'mean'),
                median_seed_seconds=('total_train_sec', 'median'),
            )
            .reset_index())
        train_agg.to_parquet(run_root / 'training_aggregate.parquet', index=False)
        print(f'  wrote training_aggregate.parquet ({len(train_agg)} rows)')
        out['training_aggregate'] = train_agg
    else:
        print('  no curves.parquet files found — skipping training aggregation')

    # ── Quick at-a-glance prints ──────────────────────────
    if out['training_aggregate'] is not None:
        print('\n── training summary (per unit, across seeds) ──')
        print(out['training_aggregate'].to_string(index=False))
    if out['acq_aggregate'] is not None:
        print('\n── acq summary (per unit × temp) ──')
        cols = ['unit_label', 'temp_label', 'n_seeds_contributing',
                'success_rate_iqm', 'success_rate_p25', 'success_rate_p75',
                'unit_pass_rate_across_seeds']
        print(out['acq_aggregate'][cols].to_string(index=False))
    if out['probe_aggregate'] is not None:
        print('\n── probe summary (per unit × probe × tag × temp) ──')
        cols = ['unit_label', 'probe_session_type', 'trial_tag', 'temp_label',
                'n_seeds_contributing', 'success_rate_iqm',
                'success_rate_p25', 'success_rate_p75']
        print(out['probe_aggregate'][cols].to_string(index=False))

    return out


# ==========================================================================
# visualization (training / acq / probe / performance profiles)
# ==========================================================================
import matplotlib.pyplot as plt



# ── numpy replacements for rliable (avoids pandas-3 / arch / statsmodels conflict) ──
def _iqm_np(arr: np.ndarray) -> float:
    """Interquartile mean: mean of values within [Q1, Q3]."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float('nan')
    if len(arr) == 1:
        return float(arr[0])
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    keep = arr[(arr >= q1) & (arr <= q3)]
    return float(keep.mean()) if len(keep) else float(arr.mean())


def _iqm_ci(per_seed_scores: np.ndarray, reps: int = 2000,
            seed: int = 0) -> tuple[float, float, float]:
    """IQM + 95% percentile-bootstrap CI from a per-seed score array."""
    arr = np.asarray(per_seed_scores, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float('nan'), float('nan'), float('nan')
    if len(arr) == 1:
        v = float(arr[0])
        return v, v, v
    rng     = np.random.default_rng(seed)
    n       = len(arr)
    samples = rng.integers(0, n, size=(reps, n))
    boots   = np.array([_iqm_np(arr[idx]) for idx in samples])
    lo, hi  = np.percentile(boots, [2.5, 97.5])
    return _iqm_np(arr), float(lo), float(hi)


def _perf_profile(scores_matrix: np.ndarray, tau: np.ndarray,
                  reps: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Performance profile P(score >= tau) over (seeds × tasks) cells.

    Returns (point, ci) where:
      point: shape (len(tau),)
      ci:    shape (2, len(tau)) — [lo, hi] at 95%
    """
    arr = np.asarray(scores_matrix, dtype=float)
    arr = np.nan_to_num(arr, nan=np.nanmean(arr) if np.any(~np.isnan(arr)) else 0.0)
    flat = arr.reshape(-1)
    point = np.array([(flat >= t).mean() for t in tau])

    rng = np.random.default_rng(seed)
    n   = len(flat)
    boots = np.empty((reps, len(tau)))
    for r in range(reps):
        idx        = rng.integers(0, n, size=n)
        resampled  = flat[idx]
        boots[r]   = [(resampled >= t).mean() for t in tau]
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    return point, ci


def plot_training_curves(run_root: Path | None = None, show: bool = True):
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    curves_paths = sorted(run_root.glob('*/seed_*/curves.parquet'))
    if not curves_paths:
        print('  no curves.parquet under', run_root, '— skipping training curves'); return
    if not curves_paths:
        print('no curves.parquet — skipping plot_training_curves')
        return
    all_curves = pd.concat([pd.read_parquet(p) for p in curves_paths], ignore_index=True)

    units = sorted(all_curves['unit_label'].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(units), 1)))

    for unit, color in zip(units, colors):
        sub = all_curves[all_curves['unit_label'] == unit]
        for ax, col, title in zip(axes, ['train_loss', 'val_loss'], ['Train loss', 'Val loss']):
            stats = (sub.groupby('epoch')[col]
                     .agg(median='median',
                          p25=lambda x: x.quantile(0.25),
                          p75=lambda x: x.quantile(0.75))
                     .reset_index())
            ax.plot(stats['epoch'], stats['median'], color=color, label=unit, lw=2)
            ax.fill_between(stats['epoch'], stats['p25'], stats['p75'], alpha=0.25, color=color)
            ax.set_title(title); ax.set_xlabel('epoch'); ax.set_ylabel('loss')
            ax.grid(True, alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=9)
    fig.suptitle(f'Training curves (median + p25/p75 across seeds, n={all_curves["seed"].nunique()})')
    fig.tight_layout()
    out = FIGURES_DIR / 'training_curves.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_acq_sanity(run_root: Path | None = None, show: bool = True):
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    acq_paths = sorted(run_root.glob('*/seed_*/acq_inference.parquet'))
    if not acq_paths:
        print('  no acq_inference.parquet under', run_root, '— skipping acq sanity'); return
    if not acq_paths:
        print('no acq_inference.parquet — skipping plot_acq_sanity')
        return
    all_acq = pd.concat([pd.read_parquet(p) for p in acq_paths], ignore_index=True)
    per_seed = (all_acq.groupby(['unit_label', 'temp_label', 'seed'])
                .agg(n_completed=('dt_completed', 'sum'),
                     n_trials=('dt_completed', 'count'))
                .reset_index())
    per_seed['rate'] = per_seed['n_completed'] / per_seed['n_trials']

    units = sorted(per_seed['unit_label'].unique())
    temps = sorted(per_seed['temp_label'].unique())
    n_units = len(units)
    fig, axes = plt.subplots(1, n_units, figsize=(max(4 * n_units, 5), 5), sharey=True)
    if n_units == 1: axes = [axes]
    pass_rate = ACQ_PASS_COMPLETED_TRIALS / ACQ_INFERENCE_TRIALS
    rng = np.random.RandomState(0)
    for ax, unit in zip(axes, units):
        sub = per_seed[per_seed['unit_label'] == unit]
        for i, temp in enumerate(temps):
            rates = sub[sub['temp_label'] == temp]['rate'].values
            jitter = rng.uniform(-0.1, 0.1, size=len(rates))
            ax.scatter(np.full(len(rates), i) + jitter, rates,
                       s=80, alpha=0.7, color='steelblue', edgecolors='black', zorder=3)
            if len(rates):
                ax.plot([i - 0.25, i + 0.25], [rates.mean(), rates.mean()],
                        color='black', lw=2, zorder=4)
        ax.axhline(pass_rate, color='red', linestyle='--', alpha=0.7, zorder=2,
                   label=f'pass threshold ({ACQ_PASS_COMPLETED_TRIALS}/{ACQ_INFERENCE_TRIALS} = {pass_rate:.0%})')
        ax.set_xticks(range(len(temps))); ax.set_xticklabels(temps)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel('inference temperature')
        ax.set_title(unit)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('per-seed completion rate')
    axes[0].legend(loc='lower right', fontsize=9)
    fig.suptitle('Acquisition sanity check (dots = seeds; bar = mean)')
    fig.tight_layout()
    out = FIGURES_DIR / 'acq_sanity.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def _per_seed_probe_scores(run_root: Path) -> pd.DataFrame:
    paths = sorted(run_root.glob('*/seed_*/probes.parquet'))
    if not paths:
        print('  no probes.parquet under', run_root); return pd.DataFrame()
    if not paths:
        return pd.DataFrame()
    all_probes = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    per_seed = (all_probes.groupby(['unit_label', 'probe_session_type', 'trial_tag', 'temp_label', 'seed'])
                .agg(n_trials=('dt_completed', 'count'),
                     n_completed=('dt_completed', 'sum'))
                .reset_index())
    per_seed['rate'] = per_seed['n_completed'] / per_seed['n_trials']
    return per_seed


def plot_probe_performance(run_root: Path | None = None, show: bool = True, bootstrap_reps: int = 2000):
    """Grouped bars per (probe × tag × temp); heights = IQM, error bars = 95% percentile bootstrap CI."""
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    per_seed = _per_seed_probe_scores(run_root)
    if per_seed.empty:
        print('no probes.parquet — skipping plot_probe_performance')
        return

    units     = sorted(per_seed['unit_label'].unique())
    probes    = sorted(per_seed['probe_session_type'].unique())
    temps     = sorted(per_seed['temp_label'].unique())
    tag_order = ['trained', 'probe_trained', 'novel', 'reversal']

    n_units, n_probes = len(units), len(probes)
    fig, axes = plt.subplots(n_units, n_probes,
                             figsize=(max(4 * n_probes, 6), max(3.8 * n_units, 4)),
                             sharey=True, squeeze=False)

    for ui, unit in enumerate(units):
        for pi, probe in enumerate(probes):
            ax = axes[ui, pi]
            cell = per_seed[(per_seed['unit_label'] == unit) &
                            (per_seed['probe_session_type'] == probe)]
            tags_here = [t for t in tag_order if t in cell['trial_tag'].unique()]
            tags_here.extend(sorted(t for t in cell['trial_tag'].unique() if t not in tag_order))
            x = np.arange(len(tags_here))
            n_temps = len(temps)
            width = 0.8 / max(n_temps, 1)

            for i, temp in enumerate(temps):
                pts, los, his = [], [], []
                for tag in tags_here:
                    scores = cell[(cell['temp_label'] == temp) &
                                  (cell['trial_tag'] == tag)]['rate'].values
                    iqm, lo, hi = _iqm_ci(scores, reps=bootstrap_reps)
                    pts.append(iqm); los.append(lo); his.append(hi)
                pts, los, his = np.array(pts), np.array(los), np.array(his)
                errs = np.array([np.maximum(pts - los, 0), np.maximum(his - pts, 0)])
                offset = (i - (n_temps - 1) / 2) * width
                ax.bar(x + offset, pts, width, label=temp, yerr=errs, capsize=3, edgecolor='black')
            ax.set_xticks(x); ax.set_xticklabels(tags_here, rotation=25, ha='right', fontsize=9)
            ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3, axis='y')
            if ui == 0:
                ax.set_title(probe, fontsize=10)
            if pi == 0:
                ax.set_ylabel(f'{unit}\nsuccess rate (IQM ± 95% CI)')
            if ui == 0 and pi == n_probes - 1:
                ax.legend(loc='upper right', fontsize=8)
    fig.suptitle(f'Probe performance (DT) — IQM + percentile bootstrap CI, reps={bootstrap_reps}')
    fig.tight_layout()
    out = FIGURES_DIR / 'probe_performance.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_performance_profiles(run_root: Path | None = None, show: bool = True, reps: int = 2000):
    """P(success_rate >= tau) across all (probe x tag) tasks, one curve per temp."""
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    per_seed = _per_seed_probe_scores(run_root)
    if per_seed.empty:
        print('no probes.parquet — skipping plot_performance_profiles')
        return

    units = sorted(per_seed['unit_label'].unique())
    temps = sorted(per_seed['temp_label'].unique())
    tau   = np.linspace(0.0, 1.0, 51)

    fig, axes = plt.subplots(1, len(units), figsize=(max(5 * len(units), 5), 4), sharey=True, squeeze=False)
    axes = axes[0]
    palette = dict(zip(temps, plt.cm.tab10(np.linspace(0, 1, len(temps)))))
    for ax, unit in zip(axes, units):
        sub   = per_seed[per_seed['unit_label'] == unit]
        tasks = sorted({(p, t) for p, t in zip(sub['probe_session_type'], sub['trial_tag'])})
        seeds = sorted(sub['seed'].unique())
        for temp in temps:
            arr = np.full((len(seeds), len(tasks)), np.nan)
            for r, sd in enumerate(seeds):
                for c, (p, t) in enumerate(tasks):
                    cell = sub[(sub['temp_label'] == temp) & (sub['seed'] == sd)
                               & (sub['probe_session_type'] == p) & (sub['trial_tag'] == t)]
                    if len(cell):
                        arr[r, c] = float(cell['rate'].iloc[0])
            pt, ci = _perf_profile(arr, tau, reps=reps)
            color = palette[temp]
            ax.plot(tau, pt, color=color, label=temp, lw=2)
            ax.fill_between(tau, ci[0], ci[1], color=color, alpha=0.25)
        ax.set_title(unit); ax.grid(True, alpha=0.3)
        ax.set_xlabel(r'Success rate threshold $\tau$')
        ax.set_ylabel(r'P(score $\geq\tau$)')
        ax.set_ylim(0, 1.02); ax.set_xlim(0, 1)
        ax.legend(loc='upper right', fontsize=9)

    fig.suptitle(f'Performance profiles across (probe x tag) tasks (bootstrap CI, reps={reps})')
    fig.tight_layout()
    out = FIGURES_DIR / 'performance_profiles.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


# ==========================================================================
# DT diagnostics — path replay + attention
# ==========================================================================
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from corner_maze_rl.env.constants import WELL_LOCATIONS, CUE_LOCATIONS

# ── Maze layout helper ──────────────────────────────────
def _draw_maze_skeleton(ax):
    """Draw the 13×13 maze skeleton (valid floor cells, wells, cues)."""
    # Valid floor cells: 3 horizontal corridors (y=2,6,10) and 4 arms
    valid = set()
    for j in range(9):
        for ay in (2, 6, 10):
            valid.add((j + 2, ay))
    for ax_off in (2, 6, 10):
        for j in range(3):
            valid.add((ax_off, j + 3))
            valid.add((ax_off, j + 7))
    # The four well corners
    for wx, wy in WELL_LOCATIONS:
        valid.add((wx, wy))
    # Plot floor as light cells
    for (x, y) in valid:
        ax.add_patch(mpatches.Rectangle((x - 0.5, y - 0.5), 1, 1,
                                         facecolor='lightgray', alpha=0.4, edgecolor='none'))
    # Wells
    for wx, wy in WELL_LOCATIONS:
        ax.add_patch(mpatches.Rectangle((wx - 0.4, wy - 0.4), 0.8, 0.8,
                                         facecolor='none', edgecolor='steelblue', lw=1.5))
    # Cues (the four cardinal cue display positions)
    for cx, cy in CUE_LOCATIONS:
        ax.add_patch(mpatches.Circle((cx, cy), 0.3, facecolor='gold', edgecolor='black', lw=0.5))
    ax.set_xlim(-0.5, 12.5); ax.set_ylim(12.5, -0.5)  # y-down for screen coords
    ax.set_aspect('equal')
    ax.set_xticks(range(13)); ax.set_yticks(range(13))
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.2)


# ── Path replay ─────────────────────────────────────────
def plot_path_replay(run_root: Path | None = None,
                     probe: str | None = None,
                     temp_label: str = 'det',
                     seed: int | None = None,
                     trial_idx: int | None = None,
                     show: bool = True):
    """Plot one trial's grid trajectory. Defaults pick the first completed (or first) trial."""
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    paths = sorted(run_root.glob('*/seed_*/probe_trajectory.parquet'))
    if not paths:
        print('no probe_trajectory.parquet — skipping plot_path_replay')
        return
    traj = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)

    if seed is None:       seed       = int(traj['seed'].min())
    if probe is None:      probe      = sorted(traj['probe_session_type'].unique())[0]
    # Filter to (seed, probe, temp, repeat_idx=0)
    sub = traj[(traj['seed'] == seed) & (traj['probe_session_type'] == probe)
               & (traj['temp_label'] == temp_label) & (traj['repeat_idx'] == 0)]
    if sub.empty:
        print(f'no trajectory for seed={seed} probe={probe!r} temp={temp_label!r} — skipping')
        return
    # Pick the trial: first completed, else first
    if trial_idx is None:
        completed_trials = sub[sub['env_reward'] > 0.5]['trial_id'].unique()
        trial_idx = int(completed_trials[0]) if len(completed_trials) else int(sub['trial_id'].min())
    trial = sub[sub['trial_id'] == trial_idx].sort_values('step').reset_index(drop=True)
    if trial.empty:
        print(f'no trial_id={trial_idx} — skipping')
        return

    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_maze_skeleton(ax)

    xs, ys = trial['grid_x'].values, trial['grid_y'].values
    # Color trajectory by step (viridis)
    segs = np.array([[xs[:-1], ys[:-1]], [xs[1:], ys[1:]]]).transpose(2, 0, 1)
    lc = LineCollection(segs, cmap='viridis', linewidths=2.5)
    lc.set_array(np.arange(len(xs) - 1))
    ax.add_collection(lc)
    plt.colorbar(lc, ax=ax, shrink=0.7, label='step within trial')
    # Start (green) and end (red)
    ax.scatter([xs[0]], [ys[0]], s=200, c='lime', edgecolors='black', zorder=5, label='start')
    ax.scatter([xs[-1]], [ys[-1]], s=200, c='red', edgecolors='black', zorder=5,
               marker='X' if (trial['env_reward'].iloc[-1] > 0.5) else 's',
               label='reward' if (trial['env_reward'].iloc[-1] > 0.5) else 'end (no reward)')
    ax.legend(loc='upper right', fontsize=9)
    tag = trial['trial_tag'].iloc[0]
    ax.set_title(f'{probe} • seed={seed} temp={temp_label} • trial {trial_idx} ({tag}) • '
                 f'{len(trial)} steps')
    fig.tight_layout()
    out = FIGURES_DIR / 'path_replay.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


# ── Attention aggregation ───────────────────────────────
def _load_probe_attention_files(run_root: Path) -> list[dict]:
    """Load all saved probe attention .pt files. Returns list of dicts."""
    out = []
    for p in sorted(run_root.glob('*/seed_*/attention/probe_*.pt')):
        try:
            data = torch.load(p, weights_only=False)
            data['_path'] = p
            out.append(data)
        except Exception as e:
            print(f'  [warn] failed to load {p}: {e}')
    return out


def _decode_attention_to_modality_grid(saved: dict) -> np.ndarray | None:
    """From a saved attention dict, return a (n_heads, K, 3) array averaged over steps.

    The saved 'episode_attention' is a list (per env step) of (n_heads, ctx_K * 3) tensors.
    Each column j is at relative step_offset = (j // 3) - (ctx_K - 1), modality = j % 3.
    We aggregate over time by averaging across all per-step rows, binning by (offset, modality).
    Modality index: 0=R, 1=s, 2=a.
    Returns array of shape (n_heads, K, 3) where K = (max step_offset range) = full K context.
    """
    ep_attn = saved.get('episode_attention', [])
    if not ep_attn:
        return None
    n_heads = ep_attn[0].shape[0]
    # Aggregate
    sum_grid = np.zeros((n_heads, K, 3), dtype=np.float64)
    cnt_grid = np.zeros((n_heads, K, 3), dtype=np.int64)
    for step_attn in ep_attn:
        arr = step_attn.numpy() if hasattr(step_attn, 'numpy') else np.asarray(step_attn)
        ctx_len = arr.shape[1] // 3
        for j in range(arr.shape[1]):
            offset = (j // 3) - (ctx_len - 1)   # in [-(ctx_len-1), 0]
            modality = j % 3
            offset_idx = offset + (K - 1)        # remap to [0, K-1]
            if 0 <= offset_idx < K:
                sum_grid[:, offset_idx, modality] += arr[:, j]
                cnt_grid[:, offset_idx, modality] += 1
    with np.errstate(invalid='ignore'):
        mean_grid = np.where(cnt_grid > 0, sum_grid / np.maximum(cnt_grid, 1), 0.0)
    return mean_grid


def plot_attention_summary(run_root: Path | None = None, show: bool = True):
    """Per-probe: avg attention by step_offset, split by modality (R/s/a). Averaged over heads."""
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    attns = _load_probe_attention_files(run_root)
    if not attns:
        print('no probe attention .pt files — skipping plot_attention_summary')
        return

    # Group by probe; average across all (seed × probe attention files)
    probes = sorted({d['probe_session_type'] for d in attns})
    fig, axes = plt.subplots(1, len(probes), figsize=(max(4 * len(probes), 6), 4),
                              sharey=True, squeeze=False)
    axes = axes[0]
    offsets = np.arange(-(K - 1), 1)
    mod_names = ['R (return)', 's (state)', 'a (action)']
    mod_colors = ['tab:red', 'tab:blue', 'tab:green']

    for ax, probe in zip(axes, probes):
        grids = [g for d in attns if d['probe_session_type'] == probe
                 and (g := _decode_attention_to_modality_grid(d)) is not None]
        if not grids:
            ax.set_title(f'{probe}\n(no attention data)')
            continue
        # Average over (files × heads): (K, 3)
        avg = np.stack(grids).mean(axis=0).mean(axis=0)
        for m in range(3):
            ax.plot(offsets, avg[:, m], color=mod_colors[m], lw=2, label=mod_names[m])
        ax.set_xlabel('relative step (0 = current)')
        ax.set_xlim(-(K - 1), 0)
        ax.set_title(probe, fontsize=10)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('avg attention weight')
    axes[0].legend(loc='upper left', fontsize=9)
    fig.suptitle(f'Probe attention by step-offset + modality (last-layer, avg over heads × seeds × steps)')
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_summary.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_attention_heatmap(run_root: Path | None = None, show: bool = True):
    """Per-(probe × modality): head × step_offset heatmap (averaged over files + steps)."""
    if run_root is None: run_root = RUN_ROOT
    run_root = Path(run_root)
    attns = _load_probe_attention_files(run_root)
    if not attns:
        print('no probe attention .pt files — skipping plot_attention_heatmap')
        return

    probes = sorted({d['probe_session_type'] for d in attns})
    mod_names = ['R', 's', 'a']
    fig, axes = plt.subplots(len(probes), 3, figsize=(12, max(2.8 * len(probes), 4)),
                              squeeze=False)
    offsets = np.arange(-(K - 1), 1)

    for ri, probe in enumerate(probes):
        grids = [g for d in attns if d['probe_session_type'] == probe
                 and (g := _decode_attention_to_modality_grid(d)) is not None]
        if not grids:
            for ci in range(3):
                axes[ri, ci].axis('off')
            continue
        avg = np.stack(grids).mean(axis=0)   # (n_heads, K, 3)
        n_heads = avg.shape[0]
        for ci in range(3):
            ax = axes[ri, ci]
            im = ax.imshow(avg[:, :, ci], aspect='auto', origin='lower',
                            extent=[offsets[0], offsets[-1], -0.5, n_heads - 0.5],
                            cmap='magma')
            ax.set_yticks(range(n_heads))
            if ci == 0:
                ax.set_ylabel(f'{probe}\nhead', fontsize=8)
            if ri == 0:
                ax.set_title(f'modality {mod_names[ci]}', fontsize=10)
            if ri == len(probes) - 1:
                ax.set_xlabel('relative step (0 = current)')
            plt.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle('Probe attention heatmap (head × step-offset, per modality)')
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_heatmap.png'
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


# ==========================================================================
# richer attention diagnostics
# ==========================================================================
# ── Richer attention diagnostics (file-based aggregates + live full matrix) ──
# Builds on Cell 13's three plots with: per-stream mass over time, temporal
# receptive-field heatmaps, per-head modality specialization, effective-horizon
# traces, the full 3K×3K attention matrix, and the R/s/a query→key flow matrix.
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm

_MOD_NAMES  = ['R (return)', 's (state)', 'a (action)']
_MOD_SHORT  = ['R', 's', 'a']
_MOD_COLORS = ['tab:red', 'tab:blue', 'tab:green']


def _smooth(x: np.ndarray, w: int = 51) -> np.ndarray:
    """Centered moving average; returns x unchanged if shorter than the window."""
    x = np.asarray(x, dtype=float)
    if len(x) < w or w < 2:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode='same')


def _probe_step_stats(saved: dict):
    """Decode one saved probe attention file (state-query row per env step).

    Returns dict with per-step arrays (length T = n env steps):
      mass      (T, 3)  attention mass on R/s/a (avg over heads, sums≈1 per step)
      centroid  (T,)    attention-weighted mean #steps back (effective lookback)
      entropy   (T,)    Shannon entropy over step-offsets (memory spread, nats)
      heat      (T, K)  per-offset total attention, offset 0 (current) at last col
      head_mass (n_heads, 3)  per-head R/s/a mass, summed over all steps (un-normalized)
      trial_ids (T,)
    """
    ep = saved.get('episode_attention', [])
    if not ep:
        return None
    n_heads = ep[0].shape[0]
    T = len(ep)
    mass     = np.zeros((T, 3))
    centroid = np.full(T, np.nan)
    entropy  = np.full(T, np.nan)
    heat     = np.full((T, K), np.nan)
    head_mass = np.zeros((n_heads, 3))
    for t, step in enumerate(ep):
        arr = step.numpy() if hasattr(step, 'numpy') else np.asarray(step)  # (n_heads, ctx*3)
        ctx = arr.shape[1] // 3
        av  = arr.mean(0)                                   # (ctx*3,) avg over heads
        for m in range(3):
            mass[t, m]       = av[m::3].sum()
            head_mass[:, m] += arr[:, m::3].sum(1)
        tot_by_off = np.array([av[3 * i:3 * i + 3].sum() for i in range(ctx)])  # oldest→current
        s = tot_by_off.sum()
        if s > 0:
            p    = tot_by_off / s
            offs = np.arange(ctx) - (ctx - 1)              # -(ctx-1) … 0
            centroid[t] = float((p * (-offs)).sum())
            entropy[t]  = float(-(p[p > 0] * np.log(p[p > 0])).sum())
            heat[t, K - ctx:K] = tot_by_off
    tids = np.asarray(saved.get('trial_ids', np.zeros(T, int)))[:T]
    return {'mass': mass, 'centroid': centroid, 'entropy': entropy, 'heat': heat,
            'head_mass': head_mass, 'trial_ids': tids, 'n_heads': n_heads,
            'probe': saved.get('probe_session_type', '?')}


def plot_attention_modality_mass(run_root: Path | None = None, show: bool = True):
    """Per probe: how attention mass splits across R/s/a as the rollout unfolds.

    Left = mass vs env step (smoothed stacked area). Right = mass vs trial-timestep
    (mean over steps sharing a within-trial index) — reveals whether the DT leans on
    return vs state vs action differently early vs late in a trial.
    """
    if run_root is None: run_root = RUN_ROOT
    attns = _load_probe_attention_files(Path(run_root))
    stats = [s for d in attns if (s := _probe_step_stats(d)) is not None]
    if not stats:
        print('no probe attention — skipping plot_attention_modality_mass'); return
    n = len(stats)
    fig, axes = plt.subplots(n, 2, figsize=(13, max(3 * n, 3)), squeeze=False)
    for ri, st in enumerate(stats):
        T = st['mass'].shape[0]
        axL = axes[ri, 0]
        sm = np.stack([_smooth(st['mass'][:, m]) for m in range(3)], 1)
        axL.stackplot(np.arange(T), sm.T, labels=_MOD_NAMES, colors=_MOD_COLORS, alpha=0.85)
        axL.set_xlim(0, T); axL.set_ylim(0, 1)
        axL.set_ylabel(f"{st['probe']}\nmass fraction", fontsize=8)
        if ri == 0:
            axL.set_title('R/s/a attention mass vs env step (smoothed)', fontsize=10)
            axL.legend(loc='upper right', fontsize=7, ncol=3)
        if ri == n - 1: axL.set_xlabel('env step')
        # vs trial timestep
        axR = axes[ri, 1]
        # within-trial index = running count since trial_id changed
        tids = st['trial_ids']; within = np.zeros(len(tids), int); c = 0; prev = tids[0] if len(tids) else 0
        for i, ti in enumerate(tids):
            if ti != prev: c = 0; prev = ti
            within[i] = c; c += 1
        maxw = int(within.max()) + 1 if len(within) else 1
        binned = np.full((maxw, 3), np.nan)
        for w in range(maxw):
            sel = within == w
            if sel.any(): binned[w] = st['mass'][sel].mean(0)
        for m in range(3):
            axR.plot(np.arange(maxw), binned[:, m], color=_MOD_COLORS[m], lw=1.5, label=_MOD_SHORT[m])
        axR.set_xlim(0, min(maxw, 300)); axR.set_ylim(0, 1); axR.grid(True, alpha=0.3)
        if ri == 0:
            axR.set_title('mass vs within-trial timestep', fontsize=10)
            axR.legend(loc='upper right', fontsize=8, ncol=3)
        if ri == n - 1: axR.set_xlabel('steps since trial start')
    fig.suptitle('Attention stream reliance (last layer, avg over heads)')
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_modality_mass.png'
    fig.savefig(out, dpi=120, bbox_inches='tight'); print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_attention_temporal_heatmap(run_root: Path | None = None, show: bool = True):
    """Per probe: env step (y) × relative offset (x) heatmap of total attention.

    Shows the temporal receptive field filling in and where the DT keeps looking
    back. PowerNorm(0.4) compresses dynamic range so the long memory tail is visible.
    """
    if run_root is None: run_root = RUN_ROOT
    attns = _load_probe_attention_files(Path(run_root))
    stats = [s for d in attns if (s := _probe_step_stats(d)) is not None]
    if not stats:
        print('no probe attention — skipping plot_attention_temporal_heatmap'); return
    n = len(stats)
    fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 5), 4.5), squeeze=False)
    for ci, st in enumerate(stats):
        H = st['heat']; T = H.shape[0]
        ds = max(1, T // 700)
        Hs = H[::ds]
        vmax = np.nanpercentile(Hs, 99) if np.isfinite(Hs).any() else 1.0
        ax = axes[0, ci]
        im = ax.imshow(Hs, aspect='auto', origin='upper', cmap='magma',
                       norm=PowerNorm(0.4, vmin=0, vmax=max(vmax, 1e-6)),
                       extent=[-(K - 1), 0, T, 0])
        ax.set_title(st['probe'], fontsize=9)
        ax.set_xlabel('relative step (0 = current)')
        if ci == 0: ax.set_ylabel('env step')
        plt.colorbar(im, ax=ax, shrink=0.8, label='attention')
    fig.suptitle('Attention vs step-offset over the rollout (PowerNorm γ=0.4)')
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_temporal_heatmap.png'
    fig.savefig(out, dpi=120, bbox_inches='tight'); print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_attention_head_modality(run_root: Path | None = None, show: bool = True):
    """Per head: fraction of attention mass spent on R vs s vs a (pooled over probes+steps).

    Grouped bars expose head specialization — e.g. a head that lives on the action
    stream vs one that tracks state. Also overlays attention entropy per head.
    """
    if run_root is None: run_root = RUN_ROOT
    attns = _load_probe_attention_files(Path(run_root))
    stats = [s for d in attns if (s := _probe_step_stats(d)) is not None]
    if not stats:
        print('no probe attention — skipping plot_attention_head_modality'); return
    n_heads = stats[0]['n_heads']
    head_mass = np.zeros((n_heads, 3))
    for st in stats: head_mass += st['head_mass']
    head_mass /= head_mass.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(max(1.4 * n_heads, 6), 4))
    x = np.arange(n_heads); w = 0.26
    for m in range(3):
        ax.bar(x + (m - 1) * w, head_mass[:, m], w, label=_MOD_SHORT[m], color=_MOD_COLORS[m])
    for h in range(n_heads):
        for m in range(3):
            ax.text(h + (m - 1) * w, head_mass[h, m] + 0.01, f'{head_mass[h, m]:.2f}',
                    ha='center', va='bottom', fontsize=7)
    ax.axhline(1 / 3, ls='--', color='gray', lw=1, alpha=0.7, label='uniform (⅓)')
    ax.set_xticks(x); ax.set_xticklabels([f'head {h}' for h in range(n_heads)])
    ax.set_ylabel('fraction of attention mass'); ax.set_ylim(0, max(0.6, head_mass.max() + 0.08))
    ax.legend(loc='upper right', fontsize=8, ncol=4)
    ax.set_title('Per-head R/s/a stream preference (pooled over probes + steps)')
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_head_modality.png'
    fig.savefig(out, dpi=120, bbox_inches='tight'); print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_attention_horizon(run_root: Path | None = None, show: bool = True):
    """Effective lookback (attention centroid) and spread (entropy) over the rollout."""
    if run_root is None: run_root = RUN_ROOT
    attns = _load_probe_attention_files(Path(run_root))
    stats = [s for d in attns if (s := _probe_step_stats(d)) is not None]
    if not stats:
        print('no probe attention — skipping plot_attention_horizon'); return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.8))
    cmap = plt.get_cmap('tab10')
    for i, st in enumerate(stats):
        T = len(st['centroid']); c = cmap(i % 10)
        ax1.plot(np.arange(T), _smooth(st['centroid']), color=c, lw=1.5, label=st['probe'])
        ax2.plot(np.arange(T), _smooth(st['entropy']),  color=c, lw=1.5, label=st['probe'])
    ax1.set_title('Effective lookback (attention centroid)'); ax1.set_ylabel('mean steps back')
    ax1.set_xlabel('env step'); ax1.grid(True, alpha=0.3)
    ax1.axhline(K - 1, ls=':', color='gray', alpha=0.7); ax1.text(0, K - 1, f'  full ctx K={K}', fontsize=7, va='top')
    ax2.set_title('Attention spread (entropy over offsets)'); ax2.set_ylabel('nats')
    ax2.set_xlabel('env step'); ax2.grid(True, alpha=0.3)
    ax2.axhline(np.log(K), ls=':', color='gray', alpha=0.7); ax2.text(0, np.log(K), f'  log K', fontsize=7, va='top')
    ax1.legend(fontsize=7, loc='best')
    fig.suptitle('Effective memory horizon over the rollout')
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_horizon.png'
    fig.savefig(out, dpi=120, bbox_inches='tight'); print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


# ── Live full-matrix capture (reconstruct model from model_best.pt) ──────────
def _find_probe_with_model(run_root: Path):
    """Find a saved probe attention file whose seed dir also has model_best.pt."""
    for p in sorted(Path(run_root).glob('*/seed_*/attention/probe_*.pt')):
        ckpt = p.parent.parent / 'model_best.pt'
        if ckpt.exists():
            try:
                meta = torch.load(p, weights_only=False)
            except Exception:
                continue
            return ckpt, meta
    return None, None


def capture_full_attention(run_root: Path | None = None, n_steps: int = 4, max_steps: int = 320):
    """Rebuild the trained DT from model_best.pt and re-run one deterministic probe
    rollout capturing the full (n_heads, 3K, 3K) last-layer attention at a few
    full-context steps. Returns (list_of_capture_dicts, meta) or (None, None).

    Best-effort: needs make_dt + run_dt_episode in scope; guarded by the caller.
    """
    if run_root is None: run_root = RUN_ROOT
    ckpt_path, meta = _find_probe_with_model(Path(run_root))
    if ckpt_path is None:
        print('  no model_best.pt next to a probe attention file — skipping full-matrix capture')
        return None, None
    ckpt = torch.load(ckpt_path, weights_only=False)
    model = make_dt()
    model.load_state_dict(ckpt['state_dict']); model.eval()
    probe   = meta['probe_session_type']
    subject = meta.get('subject')
    rep_seed = meta.get('rep_seed', 0) or 0
    # sample steps where context is full (t >= K), evenly spaced under max_steps
    lo = K + 2
    cand = sorted(set(int(s) for s in np.linspace(lo, max_steps - 1, n_steps))) if max_steps > lo else [lo]
    ep = run_dt_episode(model, session_type=probe, subject=subject,
                        deterministic=True, max_steps=max_steps,
                        full_attention_steps=set(cand), seed=rep_seed)
    caps = ep.get('full_attention', [])
    print(f'  captured {len(caps)} full-matrix step(s) from {probe} (subject={subject}) at steps {[c["step"] for c in caps]}')
    return caps, {'probe': probe, 'subject': subject}


def _modality_flow(attn: np.ndarray) -> np.ndarray:
    """(n_heads, 3T, 3T) → (n_heads, 3, 3) mean attention from query-modality→key-modality,
    row-normalized so each query modality's row sums to 1 (where it has any mass)."""
    H, N, _ = attn.shape
    flow = np.zeros((H, 3, 3))
    for qm in range(3):
        qrows = np.arange(qm, N, 3)
        for km in range(3):
            kcols = np.arange(km, N, 3)
            flow[:, qm, km] = attn[:, qrows][:, :, kcols].mean((1, 2))
    rs = flow.sum(2, keepdims=True)
    return np.divide(flow, rs, out=np.zeros_like(flow), where=rs > 0)


def plot_full_attention_matrix(caps, meta, show: bool = True):
    """Heatmap of the full last-layer attention matrix at one full-context step.

    Top row: per-head 3K×3K matrices. Bottom: head-average, plus a zoom on the most
    recent 16 timesteps (48×48) where the R/s/a interleave is legible. Tick triples
    mark R/s/a token blocks.
    """
    if not caps:
        print('no full-matrix capture — skipping plot_full_attention_matrix'); return
    cap = caps[len(caps) // 2]                  # a mid rollout, full-context step
    A = cap['attn'].numpy() if hasattr(cap['attn'], 'numpy') else np.asarray(cap['attn'])  # (H,N,N)
    H, N, _ = A.shape; T = N // 3
    fig = plt.figure(figsize=(4 * max(H, 3), 8.5))
    gs = fig.add_gridspec(2, max(H, 3))
    for h in range(H):
        ax = fig.add_subplot(gs[0, h])
        im = ax.imshow(A[h], cmap='magma', norm=PowerNorm(0.4), aspect='equal')
        ax.set_title(f'head {h}', fontsize=9)
        ax.set_xlabel('key token'); ax.set_ylabel('query token') if h == 0 else None
        plt.colorbar(im, ax=ax, shrink=0.7)
    axm = fig.add_subplot(gs[1, 0])
    Aavg = A.mean(0)
    im = axm.imshow(Aavg, cmap='magma', norm=PowerNorm(0.4), aspect='equal')
    axm.set_title('head-average', fontsize=9); axm.set_xlabel('key token'); axm.set_ylabel('query token')
    plt.colorbar(im, ax=axm, shrink=0.7)
    # zoom on last 16 timesteps
    z = min(16, T); sl = slice(N - 3 * z, N)
    axz = fig.add_subplot(gs[1, 1])
    imz = axz.imshow(Aavg[sl, sl], cmap='magma', norm=PowerNorm(0.4), aspect='equal',
                     extent=[0, 3 * z, 3 * z, 0])
    for k in range(0, 3 * z + 1, 3):
        axz.axhline(k, color='cyan', lw=0.3, alpha=0.5); axz.axvline(k, color='cyan', lw=0.3, alpha=0.5)
    axz.set_title(f'head-avg · last {z} timesteps (R/s/a triplets)', fontsize=9)
    axz.set_xlabel('key token'); axz.set_ylabel('query token')
    # modality legend strip
    axl = fig.add_subplot(gs[1, 2]); axl.axis('off')
    for m in range(3):
        axl.add_patch(plt.Rectangle((0.1, 0.7 - 0.15 * m), 0.12, 0.1, color=_MOD_COLORS[m]))
        axl.text(0.26, 0.75 - 0.15 * m, _MOD_NAMES[m], fontsize=10, va='center')
    axl.text(0.1, 0.95, 'token order per step:\nR → s → a (interleaved)', fontsize=9, va='top')
    fig.suptitle(f"Full last-layer attention · {meta['probe']} · step {cap['step']} (ctx K={cap['ctx_K']}) · {N}×{N}")
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_full_matrix.png'
    fig.savefig(out, dpi=120, bbox_inches='tight'); print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


def plot_modality_flow_matrix(caps, meta, show: bool = True):
    """3×3 query-modality → key-modality flow: of the attention a token of modality X
    emits, what fraction lands on modality Y? Averaged over captured steps. This is the
    'which R/s/a combos co-activate' view. Per-head panels + head-average."""
    if not caps:
        print('no full-matrix capture — skipping plot_modality_flow_matrix'); return
    flows = []
    for cap in caps:
        A = cap['attn'].numpy() if hasattr(cap['attn'], 'numpy') else np.asarray(cap['attn'])
        flows.append(_modality_flow(A))
    flow = np.stack(flows).mean(0)               # (H,3,3)
    H = flow.shape[0]
    panels = [(f'head {h}', flow[h]) for h in range(H)] + [('head-average', flow.mean(0))]
    # Diverging scale centered on uniform (1/3): red = attends more than chance, blue = less.
    span = max(0.02, float(np.abs(np.stack([M for _, M in panels]) - 1 / 3).max()))
    norm = TwoSlopeNorm(vcenter=1 / 3, vmin=1 / 3 - span, vmax=1 / 3 + span)
    fig, axes = plt.subplots(1, H + 1, figsize=(3 * (H + 1), 3.2), squeeze=False)
    axes = axes[0]
    for ax, (title, M) in zip(axes, panels):
        im = ax.imshow(M, cmap='RdBu_r', norm=norm)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(_MOD_SHORT); ax.set_yticklabels(_MOD_SHORT)
        ax.set_xlabel('key (attended-to)')
        if ax is axes[0]: ax.set_ylabel('query (attending)')
        ax.set_title(title, fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='black', fontsize=9)
    plt.colorbar(im, ax=axes[-1], shrink=0.8, label='attention (⅓ = chance)')
    fig.suptitle(f"R/s/a query→key attention flow · {meta['probe']} "
                 f"(rows sum to 1; red > chance, blue < chance)")
    fig.tight_layout()
    out = FIGURES_DIR / 'attention_modality_flow.png'
    fig.savefig(out, dpi=120, bbox_inches='tight'); print(f'  wrote {out}')
    if show: plt.show()
    else:    plt.close(fig)


# ==========================================================================
# session-playback viewer
# ==========================================================================
from corner_maze_rl.env.corner_maze_env import CornerMazeEnv   # fixes the viewer NameError

_CKPT_CACHE = {}


def load_checkpoint_model(ckpt_path):
    """Build a DT via the injected make_dt and load a saved model_best.pt (cached)."""
    key = str(ckpt_path)
    if key in _CKPT_CACHE:
        return _CKPT_CACHE[key]
    if make_dt is None:
        raise RuntimeError('make_dt not configured — call configure(make_dt=...) first.')
    ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = make_dt()
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    _CKPT_CACHE[key] = model
    return model


def list_runs(runs_root):
    """Run dir names under runs_root that hold checkpoints or trajectory parquets,
    sorted chronologically by mtime (oldest first → newest at the bottom)."""
    runs_root = Path(runs_root)
    dirs = []
    if runs_root.is_dir():
        for d in runs_root.iterdir():
            if d.is_dir() and (next(d.glob('*/seed_*/model_best.pt'), None)
                               or next(d.glob('*/seed_*/*trajectory.parquet'), None)):
                dirs.append(d)
    dirs.sort(key=lambda d: d.stat().st_mtime)
    return [d.name for d in dirs]


def list_checkpoints(run_root):
    """[(label, path_str)] for every model_best.pt under run_root."""
    run_root = Path(run_root)
    return [(f'{p.parent.parent.name}/{p.parent.name}', str(p))
            for p in sorted(run_root.glob('*/seed_*/model_best.pt'))]


def _parse_xyz_from_pose_label(label):
    parts = str(label).split('_')
    if len(parts) < 3:
        return (None, None, None)
    try:
        return (int(parts[-3]), int(parts[-2]), int(parts[-1]))
    except ValueError:
        return (None, None, None)


def _subject_from_unit(label):
    label = str(label).split('/')[0]   # 'pi_subject_CM030/seed_1' -> 'pi_subject_CM030'
    return label.split('subject_')[-1] if 'subject_' in label else None


def episode_to_playback_df(episode):
    """Convert a run_dt_episode() log into the per-step DataFrame the viewer replays."""
    T = len(episode.get('actions', []))
    if T == 0:
        return pd.DataFrame()
    tags = [tc[3] for tc in episode.get('env_trial_configs', [])]
    rows = []
    for t in range(T):
        pose = episode['pose_labels'][t]
        x, y, d = _parse_xyz_from_pose_label(pose)
        tid = int(episode['trial_ids'][t])
        rows.append(dict(
            step=t, action=int(episode['actions'][t]),
            env_reward=float(episode['env_rewards'][t]),
            rtg_before_action=float(episode['rtg'][t]),
            trial_id=tid, trial_timestep=int(episode['trial_timesteps'][t]),
            pose_label=pose, grid_x=x, grid_y=y, direction=d,
            trial_tag=tags[tid] if tid < len(tags) else 'unknown',
        ))
    return pd.DataFrame(rows)


def build_playback_ui(run_root=None):
    """Interactive DT session-playback viewer.

    Two modes:
      • Replay recorded — step a recorded rollout's actions through a fresh env.
      • Live inference  — load a saved checkpoint and generate a rollout on the fly
        with full knob control (RTG, temperature, deterministic, seed, max steps/trials),
        then play it back. No training required.

    A run selector at the top browses every run under data/runs/ (defaults to the
    current RUN_ROOT). Returns an ipywidgets VBox.
    """
    run_root = (RUN_ROOT if run_root is None else Path(run_root))
    runs_root = run_root.parent

    import asyncio
    import io
    import json

    import ipywidgets as widgets
    from PIL import Image as PILImage

    from corner_maze_rl.env.constants import EYE_IMG_SIZE, WELL_LOCATIONS

    # ── Theme + sizing ────────────────────────────────────────
    BG_COLOR    = "#333333"
    TEXT_COLOR  = "#ffffff"
    MUTED_COLOR = "#aaaaaa"
    IMG_SIZE    = 299              # 13 * 23
    FIELD_W     = "320px"
    ACTION_NAMES = {0: 'Left', 1: 'Right', 2: 'Forward', 3: 'Enter Well', 4: 'Pause'}

    style_widget = widgets.HTML(f"""<style>
    .dt-ui, .dt-ui * {{
        background-color: {BG_COLOR} !important;
        color: {TEXT_COLOR} !important;
        border-color: {BG_COLOR} !important;
    }}
    .dt-ui {{ padding: 15px !important; }}
    .dt-ui .widget-image {{ background-color: transparent !important; }}
    .dt-ui .form-input select,
    .dt-ui .form-input input {{
        background-color: #4a4a4a !important;
        color: #ffffff !important;
        border: 1px solid #888 !important;
        border-radius: 4px !important;
        padding: 2px 6px !important;
    }}
    .dt-ui .form-button,
    .dt-ui .form-button > button {{
        background: #6a6a6a !important;
        background-color: #6a6a6a !important;
        color: #ffffff !important;
        border: 1px solid #d0d0d0 !important;
        border-radius: 4px !important;
        box-shadow: inset 0 0 0 1px #d0d0d0 !important;
        font-weight: 500 !important;
        padding: 4px 12px !important;
    }}
    .dt-ui .form-field-label {{
        font-size: 12px !important;
        font-weight: 600 !important;
        color: #c8c8c8 !important;
        margin: 6px 0 2px 0 !important;
    }}
    .dt-ui .form-status {{
        font-size: 12px !important;
        color: #c8c8c8 !important;
        margin: 8px 0 0 0 !important;
        line-height: 1.5 !important;
    }}
    .dt-ui select option {{ background-color: #4a4a4a !important; color: #ffffff !important; }}
    .dt-ui .form-rollout-picker select {{
        font-family: monospace !important;
        font-size: 12px !important;
        background-color: #4a4a4a !important;
        color: #ffffff !important;
        border: 1px solid #888 !important;
        border-radius: 4px !important;
    }}
    .dt-ui .form-rollout-picker option {{
        font-family: monospace !important;
        background-color: #4a4a4a !important;
        color: #ffffff !important;
        padding: 2px 6px !important;
    }}
    .dt-ui .form-rollout-picker option:checked {{
        background-color: #6680b0 !important;
        color: #ffffff !important;
    }}
    </style>""")

    # ── Image helpers ─────────────────────────────────────────
    zero_eye   = np.zeros((EYE_IMG_SIZE, EYE_IMG_SIZE), dtype=np.float64)
    blank_maze = np.full((23 * 13, 23 * 13, 3), 30, dtype=np.uint8)

    def _frame_to_png(frame):
        img = PILImage.fromarray(frame).resize((IMG_SIZE, IMG_SIZE), PILImage.NEAREST)
        buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()

    def _eye_to_png(eye_arr):
        gray = (np.asarray(eye_arr, dtype=np.float64) * 255).astype(np.uint8)
        img  = PILImage.fromarray(gray).resize((IMG_SIZE, IMG_SIZE), PILImage.NEAREST)
        buf  = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()

    GOAL_COLOR = (255, 140, 0)   # orange

    def _overlay_goal_square(frame, env, tile_size=23, border=3):
        """Outline each active reward well (the current goal) with an orange square."""
        state_arr = getattr(env, 'maze_state_array', None)
        if state_arr is None:
            return frame
        frame = frame.copy()
        h, w = frame.shape[:2]
        for i, (wx, wy) in enumerate(WELL_LOCATIONS):
            if state_arr[21 + i] != 1:
                continue
            ymin, ymax = wy * tile_size, min((wy + 1) * tile_size, h)
            xmin, xmax = wx * tile_size, min((wx + 1) * tile_size, w)
            frame[ymin:ymin + border, xmin:xmax] = GOAL_COLOR
            frame[ymax - border:ymax, xmin:xmax] = GOAL_COLOR
            frame[ymin:ymax, xmin:xmin + border] = GOAL_COLOR
            frame[ymin:ymax, xmax - border:xmax] = GOAL_COLOR
        return frame

    def _load_dt_trajectories(rr):
        frames = []
        for fname in ('acq_trajectory.parquet', 'probe_trajectory.parquet'):
            for p in sorted(Path(rr).glob(f'*/seed_*/{fname}')):
                df = pd.read_parquet(p)
                if 'paradigm' in df.columns:
                    df['_session_type'] = df['paradigm']
                elif 'probe_session_type' in df.columns:
                    df['_session_type'] = df['probe_session_type']
                else:
                    df['_session_type'] = '(unknown)'
                frames.append(df)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    _WELL_LOCS = {tuple(map(int, loc)) for loc in WELL_LOCATIONS}

    def _count_correct_trials(sub):
        n_correct = 0
        for _tid, trial in sub.groupby('trial_id', sort=False):
            rewards = trial['env_reward'].to_numpy()
            if not (rewards > 0.5).any():
                continue
            xs = trial['grid_x'].to_numpy(); ys = trial['grid_y'].to_numpy()
            prev_at_well = False; wrong_entry = False
            for x, y, r in zip(xs, ys, rewards):
                cur_at_well = (int(x), int(y)) in _WELL_LOCS
                if cur_at_well and not prev_at_well and r < 0.5:
                    wrong_entry = True; break
                prev_at_well = cur_at_well
            if not wrong_entry:
                n_correct += 1
        return n_correct

    # ── Shared playback state ─────────────────────────────────
    state = {'env': None, 'actions': None, 'n_steps': 0, 'current_step': 0,
             'has_eyes': False, 'seed': 0, 'label_str': '(no rollout loaded)'}
    play_state = {'running': False}
    cur = {'run_root': run_root, 'TRAJ': pd.DataFrame(), 'ROLLOUTS': pd.DataFrame()}

    # ── Display widgets ───────────────────────────────────────
    maze_widget      = widgets.Image(format='png', width=IMG_SIZE, height=IMG_SIZE, value=_frame_to_png(blank_maze))
    left_eye_widget  = widgets.Image(format='png', width=IMG_SIZE, height=IMG_SIZE, value=_eye_to_png(zero_eye))
    right_eye_widget = widgets.Image(format='png', width=IMG_SIZE, height=IMG_SIZE, value=_eye_to_png(zero_eye))
    label_widget = widgets.HTML(value='')
    info_widget  = widgets.HTML(value='')
    status_label = widgets.HTML(value=''); status_label.add_class('form-status')

    def _set_status(html, color=MUTED_COLOR):
        status_label.value = f'<div style="color:{color};">{html}</div>'

    def _render():
        env = state['env']
        if env is not None:
            frame = env.get_allocentric_frame(tile_size=23)
            maze_widget.value = _frame_to_png(_overlay_goal_square(frame, env, tile_size=23))
            if state['has_eyes']:
                try:
                    pose = env.get_pose_label()
                    le = env._pose_to_left_eye.get(pose, zero_eye)
                    re = env._pose_to_right_eye.get(pose, zero_eye)
                except Exception:
                    le = re = zero_eye
            else:
                le = re = zero_eye
            left_eye_widget.value = _eye_to_png(le); right_eye_widget.value = _eye_to_png(re)
        else:
            maze_widget.value = _frame_to_png(blank_maze)
            left_eye_widget.value = _eye_to_png(zero_eye); right_eye_widget.value = _eye_to_png(zero_eye)
        label_widget.value = (f'<div style="font-size:13px; text-align:center; margin-top:4px;">'
                              f'<b>{state["label_str"]}</b></div>')
        actions = state['actions']
        if env is not None and actions is not None and state['n_steps'] > 0:
            cs = state['current_step']; n = state['n_steps']
            total_trials = int(actions['trial_id'].max()) + 1
            cum_reward = float(actions.iloc[:cs]['env_reward'].sum()) if cs > 0 else 0.0
            if cs < n:
                row = actions.iloc[cs]
                trial_num = int(row['trial_id']) + 1; pose_str = str(row['pose_label'])
                act_idx = int(row['action']); action_str = f"{ACTION_NAMES.get(act_idx, '?')} ({act_idx})"
                rtg_str = f"{float(row['rtg_before_action']):.4f}"
            else:
                last = actions.iloc[-1]
                trial_num = int(last['trial_id']) + 1; pose_str = '—'
                action_str = '— (done)'; rtg_str = f"{float(last['rtg_before_action']):.4f}"
            info_widget.value = (
                f'<div style="font-size:13px; line-height:1.7; font-family:monospace; '
                f'text-align:center; margin-top:4px;">'
                f'<b>Trial:</b> {trial_num} / {total_trials} &nbsp; <b>Step:</b> {cs} / {n}<br>'
                f'<b>Pose:</b> <code>{pose_str}</code><br>'
                f'<b>Action:</b> {action_str} &nbsp; <b>Score:</b> {cum_reward:+.4f} &nbsp; '
                f'<b>RTG:</b> {rtg_str}</div>')
        else:
            info_widget.value = (f'<div style="font-size:13px; color:{MUTED_COLOR}; '
                                 f'text-align:center; margin-top:4px;">—</div>')

    # ── Playback engine ───────────────────────────────────────
    def _stop_play():
        play_state['running'] = False; play_button.description = '▶ Play'

    def _advance_one_step():
        if state['env'] is None or state['actions'] is None: return False
        if state['current_step'] >= state['n_steps']: return False
        row = state['actions'].iloc[state['current_step']]
        try:
            _obs, _r, terminated, truncated, _info = state['env'].step(int(row['action']))
        except Exception as exc:
            _set_status(f"env.step failed at step {state['current_step']}: {exc}", color='#f88'); return False
        state['current_step'] += 1
        cs = state['current_step']
        if cs < state['n_steps']:
            r2 = state['actions'].iloc[cs]
            x, y = state['env'].agent_pos; d = state['env'].agent_dir
            env_pose = (int(x), int(y), int(d))
            rec_pose = (int(r2['grid_x']), int(r2['grid_y']), int(r2['direction']))
            if env_pose != rec_pose:
                _set_status(f'env diverged at step {cs}: env={env_pose} vs recorded={rec_pose}', color='#fa8')
        if terminated or truncated: return False
        return True

    def _replay_to(target_step):
        env = state['env']
        if env is None or state['actions'] is None: return
        target_step = max(0, min(target_step, state['n_steps']))
        env.reset(seed=state['seed']); state['current_step'] = 0
        while state['current_step'] < target_step:
            if not _advance_one_step(): break

    async def _play_loop():
        while play_state['running']:
            advanced = _advance_one_step()
            progress.value = state['current_step']; _render()
            if not advanced: break
            await asyncio.sleep(1.0 / max(1, int(speed_slider.value)))
        _stop_play()

    def _load_episode_into_state(actions_df, env_kwargs, seed, label):
        """Build a fresh env, attach a per-step actions DataFrame, ready to play."""
        _stop_play()
        if actions_df is None or actions_df.empty:
            _set_status('No steps to play.', color='#f88'); return False
        try:
            env = CornerMazeEnv(max_steps=max(10000, len(actions_df) + 100),
                                obs_mode='view', render_mode='rgb_array', **env_kwargs)
            env.reset(seed=seed)
        except Exception as exc:
            _set_status(f'Could not build env: {type(exc).__name__}: {exc}', color='#f88'); return False
        has_eyes = False
        try:
            env._load_embeddings(); has_eyes = True
        except Exception:
            pass
        state.update(env=env, actions=actions_df.sort_values('step').reset_index(drop=True),
                     n_steps=len(actions_df), current_step=0, has_eyes=has_eyes,
                     seed=seed, label_str=label)
        progress.value = 0; progress.max = max(1, state['n_steps'])
        _set_status(f'Loaded {state["n_steps"]:,} steps. Press Play.')
        _render(); return True

    # ── Run selector + mode toggle ────────────────────────────
    _run_opts = list_runs(runs_root)
    if run_root.name not in _run_opts:
        _run_opts = _run_opts + [run_root.name]   # newest/current at the bottom
    if not _run_opts:
        _run_opts = [run_root.name]
    run_dd = widgets.Dropdown(options=_run_opts, value=run_root.name, description='Run',
                              layout=widgets.Layout(width='560px'))
    run_dd.add_class('form-input')
    mode_tb = widgets.ToggleButtons(options=[('Replay recorded', 'replay'), ('Live inference', 'live')],
                                    value='replay')

    # ── Replay picker ─────────────────────────────────────────
    _PICKER_COLS = ['source', '_session_type', 'temp_label', 'seed', 'repeat_idx']
    _COL_W = {'source': 7, 'paradigm': 26, 'temp_label': 7, 'seed': 6, 'repeat_idx': 8}

    def _fmt_row(r):
        return (f"{str(r['source']):<{_COL_W['source']}}"
                f"{str(r['paradigm']):<{_COL_W['paradigm']}}"
                f"{str(r['temp_label']):<{_COL_W['temp_label']}}"
                f"{str(int(r['seed'])):<{_COL_W['seed']}}"
                f"{str(int(r['repeat_idx'])):<{_COL_W['repeat_idx']}}"
                f"{int(r['n_correct'])}/{int(r['n_total'])}")

    _picker_header_txt = (f"{'Source':<{_COL_W['source']}}{'Paradigm':<{_COL_W['paradigm']}}"
                          f"{'Temp':<{_COL_W['temp_label']}}{'Seed':<{_COL_W['seed']}}"
                          f"{'Repeat':<{_COL_W['repeat_idx']}}Correct/Total")
    picker_header = widgets.HTML(
        f'<pre style="margin:0 0 4px 0; font-family:monospace; font-size:12px; '
        f'font-weight:600; color:#c8c8c8; white-space:pre;">{_picker_header_txt}</pre>')
    rollout_picker = widgets.Select(options=[('(no recorded rollouts)', None)], value=None,
                                    rows=12, layout=widgets.Layout(width='640px'))
    rollout_picker.add_class('form-rollout-picker')

    def _filtered():
        TRAJ = cur['TRAJ']; ROLLOUTS = cur['ROLLOUTS']
        idx = rollout_picker.value
        if idx is None or ROLLOUTS.empty or idx not in ROLLOUTS.index:
            return TRAJ.iloc[0:0]
        r = ROLLOUTS.loc[idx]
        df = TRAJ
        df = df[df['source'] == r['source']]
        df = df[df['_session_type'] == r['paradigm']]
        df = df[df['temp_label'] == r['temp_label']]
        df = df[df['seed'] == r['seed']]
        df = df[df['repeat_idx'] == r['repeat_idx']]
        return df

    # ── Live-inference knobs ──────────────────────────────────
    def _lbl(t):
        h = widgets.HTML(f'<div>{t}</div>'); h.add_class('form-field-label'); return h

    ckpt_dd    = widgets.Dropdown(options=[('(no checkpoints)', None)], value=None,
                                  layout=widgets.Layout(width=FIELD_W)); ckpt_dd.add_class('form-input')
    subject_dd = widgets.Dropdown(options=['(none)'], layout=widgets.Layout(width='150px')); subject_dd.add_class('form-input')
    session_dd = widgets.Dropdown(options=['PI acquisition'], layout=widgets.Layout(width=FIELD_W)); session_dd.add_class('form-input')
    det_cb     = widgets.Checkbox(value=True, description='deterministic (argmax)', indent=False)
    temp_text  = widgets.BoundedFloatText(value=1.0, min=0.01, max=10.0, step=0.05, layout=widgets.Layout(width='110px')); temp_text.add_class('form-input')
    rtg_auto   = widgets.Checkbox(value=True, description="auto RTG (subject default)", indent=False)
    rtg_text   = widgets.FloatText(value=0.934, step=0.01, layout=widgets.Layout(width='110px'), disabled=True); rtg_text.add_class('form-input')
    seed_text  = widgets.IntText(value=0, layout=widgets.Layout(width='110px')); seed_text.add_class('form-input')
    maxsteps   = widgets.IntText(value=600, layout=widgets.Layout(width='110px')); maxsteps.add_class('form-input')
    maxtrials  = widgets.IntText(value=1, layout=widgets.Layout(width='110px')); maxtrials.add_class('form-input')
    generate_button = widgets.Button(description='⚙ Generate rollout', layout=widgets.Layout(height='34px', width='180px'))
    generate_button.add_class('form-button')

    def _on_rtg_auto(ch):
        rtg_text.disabled = bool(ch['new'])
    rtg_auto.observe(_on_rtg_auto, names='value')

    def _on_temp_toggle(ch):
        temp_text.disabled = bool(ch['new'])   # temperature ignored when deterministic
    det_cb.observe(_on_temp_toggle, names='value')
    temp_text.disabled = True

    def _on_ckpt_change(ch):
        label = next((lbl for lbl, pth in ckpt_dd.options if pth == ch['new']), '')
        subj = _subject_from_unit(label)
        if subj and subj in list(subject_dd.options):
            subject_dd.value = subj
    ckpt_dd.observe(_on_ckpt_change, names='value')

    # ── Shared controls ───────────────────────────────────────
    speed_slider = widgets.IntSlider(value=20, min=1, max=120, step=1, description='Steps/sec',
                                     continuous_update=True, layout=widgets.Layout(width=FIELD_W))
    progress     = widgets.IntProgress(value=0, min=0, max=1, layout=widgets.Layout(width=FIELD_W))
    run_button     = widgets.Button(description='Run',    layout=widgets.Layout(height='34px', width='120px'))
    reset_button   = widgets.Button(description='Reset',  icon='undo', layout=widgets.Layout(height='34px', width='120px'))
    play_button    = widgets.Button(description='▶ Play', layout=widgets.Layout(height='34px', width='120px'))
    back_button    = widgets.Button(description='← Back', layout=widgets.Layout(height='34px', width='90px'))
    forward_button = widgets.Button(description='Step →', layout=widgets.Layout(height='34px', width='90px'))
    for b in (run_button, reset_button, play_button, back_button, forward_button, generate_button):
        b.add_class('form-button')

    # ── Callbacks ─────────────────────────────────────────────
    def on_run_click(_b):
        _stop_play()
        df = _filtered()
        if df.empty:
            _set_status('No rows for that selection.', color='#f88'); return
        actions = df.sort_values('step').reset_index(drop=True)
        subject = str(actions['subject'].iloc[0]); session_type = str(actions['_session_type'].iloc[0])
        rep_seed = int(actions['rep_seed'].iloc[0]); unit_label = str(actions['unit_label'].iloc[0])
        seed_val = int(actions['seed'].iloc[0]); repeat_idx = int(actions['repeat_idx'].iloc[0])
        temp_label_v = str(actions['temp_label'].iloc[0]); src_name = str(actions['source'].iloc[0])
        if _SUBJECT_META is None or subject not in _SUBJECT_META:
            _set_status(f'No subject metadata for {subject!r}.', color='#f88'); return
        cgo = _SUBJECT_META[subject]['cue_goal_orientation']
        sgl = _trained_goal_for_subject(subject)
        sidecar_name = 'acq_trial_configs.json' if src_name == 'acq' else 'probes_trial_configs.json'
        sidecar_path = cur['run_root'] / unit_label / f'seed_{seed_val}' / sidecar_name
        trial_configs = None
        if sidecar_path.is_file():
            with open(sidecar_path) as _f:
                configs_map = json.load(_f)
            key = (f'{temp_label_v}__{repeat_idx}' if src_name == 'acq'
                   else f'{session_type}__{temp_label_v}__{repeat_idx}')
            trial_configs = configs_map.get(key)
            if trial_configs is None:
                _set_status(f'No trial_configs entry for key {key!r}.', color='#fa8')
        else:
            _set_status(f'No {sidecar_name} found — env may diverge.', color='#fa8')
        env_kwargs = dict(session_type=session_type, agent_cue_goal_orientation=cgo,
                          start_goal_location=sgl, trial_configs=trial_configs)
        label = f'{subject} · {src_name} · {session_type} · seed={seed_val}  {temp_label_v}  rep={repeat_idx}'
        _load_episode_into_state(actions, env_kwargs, rep_seed, label)

    def on_generate_click(_b):
        _stop_play()
        ckpt_path = ckpt_dd.value
        if ckpt_path is None:
            _set_status('No checkpoint in this run to generate from.', color='#f88'); return
        if run_dt_episode is None or make_dt is None:
            _set_status('Live inference not configured (need make_dt + run_dt_episode).', color='#f88'); return
        subject = subject_dd.value
        if subject in (None, '(none)'):
            _set_status('Pick a subject.', color='#f88'); return
        det = bool(det_cb.value)
        temp = float(temp_text.value)
        target_rtg = None if rtg_auto.value else float(rtg_text.value)
        gen_seed = int(seed_text.value)
        sess = session_dd.value
        mt = int(maxtrials.value)
        _set_status('Generating rollout… (running the model)')
        try:
            model = load_checkpoint_model(ckpt_path)
            ep = run_dt_episode(model, session_type=sess, subject=subject, target_rtg=target_rtg,
                                deterministic=det, temperature=temp, seed=gen_seed,
                                max_steps=int(maxsteps.value), max_trials=(mt if mt > 0 else None))
        except Exception as exc:
            _set_status(f'Generation failed: {type(exc).__name__}: {exc}', color='#f88'); return
        df = episode_to_playback_df(ep)
        if df.empty:
            _set_status('Model produced no steps.', color='#f88'); return
        env_kwargs = dict(session_type=ep['session_type'],
                          agent_cue_goal_orientation=ep['cue_goal_orientation'],
                          start_goal_location=ep['start_goal_location'],
                          trial_configs=(ep.get('env_trial_configs') or None))
        rtg_lbl = 'auto' if target_rtg is None else f'{target_rtg:.3f}'
        tlabel = 'det' if det else f'T={temp:g}'
        reached = int(ep.get('n_trials_completed', 0))
        label = (f'LIVE · {subject} · {sess} · RTG={rtg_lbl} · {tlabel} · seed={gen_seed} '
                 f'· {reached} trial(s) reached')
        _load_episode_into_state(df, env_kwargs, gen_seed, label)

    def on_play_click(_b):
        if state['env'] is None:
            _set_status('Load a rollout first (Run or Generate).', color='#f88'); return
        if play_state['running']:
            _stop_play(); return
        if state['current_step'] >= state['n_steps']:
            on_reset_click(None)
        play_state['running'] = True; play_button.description = '⏸ Pause'
        asyncio.ensure_future(_play_loop())

    def on_forward_click(_b):
        if state['env'] is None:
            _set_status('Load a rollout first.', color='#f88'); return
        _stop_play(); _advance_one_step(); progress.value = state['current_step']; _render()

    def on_back_click(_b):
        if state['env'] is None:
            _set_status('Load a rollout first.', color='#f88'); return
        _stop_play()
        if state['current_step'] == 0: return
        _replay_to(state['current_step'] - 1)
        progress.value = state['current_step']; _set_status(f'At step {state["current_step"]}.'); _render()

    def on_reset_click(_b):
        if state['env'] is None: return
        _stop_play(); state['env'].reset(seed=state['seed']); state['current_step'] = 0
        progress.value = 0; _set_status('Reset to step 0.'); _render()

    run_button.on_click(on_run_click)
    generate_button.on_click(on_generate_click)
    reset_button.on_click(on_reset_click)
    play_button.on_click(on_play_click)
    back_button.on_click(on_back_click)
    forward_button.on_click(on_forward_click)

    # ── Run (re)loader ────────────────────────────────────────
    def _reload(rr):
        rr = Path(rr); cur['run_root'] = rr
        TRAJ = _load_dt_trajectories(rr); cur['TRAJ'] = TRAJ
        rows = []
        if not TRAJ.empty:
            for keys, sub in TRAJ.groupby(_PICKER_COLS, sort=True):
                rows.append({'source': keys[0], 'paradigm': keys[1], 'temp_label': keys[2],
                             'seed': int(keys[3]), 'repeat_idx': int(keys[4]),
                             'n_correct': _count_correct_trials(sub), 'n_total': int(sub['trial_id'].nunique())})
        ROLLOUTS = pd.DataFrame(rows); cur['ROLLOUTS'] = ROLLOUTS
        opts = [(_fmt_row(r), int(idx)) for idx, r in ROLLOUTS.iterrows()] or [('(no recorded rollouts)', None)]
        rollout_picker.options = opts; rollout_picker.value = opts[0][1]
        cks = list_checkpoints(rr)
        ckpt_dd.options = cks or [('(no checkpoints)', None)]
        ckpt_dd.value = (cks[0][1] if cks else None)
        sess_opts = sorted(TRAJ['_session_type'].unique()) if not TRAJ.empty else []
        if not sess_opts:
            sess_opts = ['PI acquisition']
        session_dd.options = sess_opts; session_dd.value = sess_opts[0]
        subj = sorted(set(filter(None, (_subject_from_unit(lbl) for lbl, _ in cks))))
        if not subj and _SUBJECT_META:
            subj = sorted(_SUBJECT_META.keys())
        subject_dd.options = subj or ['(none)']; subject_dd.value = subject_dd.options[0]
        # reset playback
        state.update(env=None, actions=None, n_steps=0, current_step=0, label_str='(no rollout loaded)')
        progress.value = 0; _render()
        _set_status(f'Run {rr.name}: {len(ROLLOUTS)} recorded rollout(s), {len(cks)} checkpoint(s).')

    def _on_run_change(ch):
        if ch['name'] == 'value' and ch['new']:
            _reload(runs_root / ch['new'])
    run_dd.observe(_on_run_change, names='value')

    # ── Layout ────────────────────────────────────────────────
    col_style = widgets.Layout(width=f'{IMG_SIZE}px', align_items='center')
    maze_col = widgets.VBox([widgets.HTML('<b>Maze</b>'), maze_widget, label_widget], layout=col_style)
    le_col   = widgets.VBox([widgets.HTML('<b>Left Eye</b>'), left_eye_widget], layout=col_style)
    re_col   = widgets.VBox([widgets.HTML('<b>Right Eye</b>'), right_eye_widget], layout=col_style)
    images_row = widgets.HBox([maze_col, widgets.HBox([le_col, re_col])], layout=widgets.Layout(margin='0 0 6px 0'))
    info_row = widgets.HBox([info_widget], layout=widgets.Layout(justify_content='center', width='100%', margin='0 0 6px 0'))

    replay_panel = widgets.VBox(
        [widgets.HTML('<div style="font-size:14px;"><b>Pick a recorded rollout</b></div>'),
         picker_header, rollout_picker,
         widgets.HBox([run_button], layout=widgets.Layout(margin='6px 0 0 0'))],
        layout=widgets.Layout(flex='1 1 0%', padding='10px', align_items='flex-start'))

    live_panel = widgets.VBox(
        [widgets.HTML('<div style="font-size:14px;"><b>Live inference knobs</b></div>'),
         _lbl('Checkpoint (unit / seed)'), ckpt_dd,
         widgets.HBox([widgets.VBox([_lbl('Subject'), subject_dd]),
                       widgets.VBox([_lbl('Seed'), seed_text])]),
         _lbl('Session type'), session_dd,
         det_cb,
         widgets.HBox([widgets.VBox([_lbl('Temperature'), temp_text]),
                       widgets.VBox([_lbl('Max steps'), maxsteps]),
                       widgets.VBox([_lbl('Max trials (0=full)'), maxtrials])]),
         rtg_auto,
         widgets.HBox([widgets.VBox([_lbl('Target RTG'), rtg_text])]),
         widgets.HBox([generate_button], layout=widgets.Layout(margin='8px 0 0 0'))],
        layout=widgets.Layout(flex='1 1 0%', padding='10px', align_items='flex-start'))

    controls_col = widgets.VBox(
        [widgets.HTML(f'<div style="font-size:12px; color:{MUTED_COLOR}; margin-bottom:8px;">'
                      'Load a rollout (Run or Generate), then press Play.</div>'),
         widgets.HBox([reset_button], layout=widgets.Layout(margin='0 0 6px 0')),
         widgets.HBox([back_button, play_button, forward_button], layout=widgets.Layout(margin='0 0 6px 0')),
         _lbl('Progress'), progress, speed_slider, status_label],
        layout=widgets.Layout(flex='0 0 360px', padding='10px', align_items='flex-start'))

    def _apply_mode(*_):
        is_live = (mode_tb.value == 'live')
        live_panel.layout.display = '' if is_live else 'none'
        replay_panel.layout.display = 'none' if is_live else ''
    mode_tb.observe(_apply_mode, names='value')

    top_bar = widgets.VBox([widgets.HBox([run_dd]), mode_tb], layout=widgets.Layout(margin='0 0 8px 0'))
    panel_row = widgets.HBox([controls_col, replay_panel, live_panel], layout=widgets.Layout(width='100%'))

    ui = widgets.VBox([style_widget, top_bar, images_row, info_row, panel_row])
    ui.add_class('dt-ui')

    _reload(run_root)     # populate pickers/knobs for the default run
    _apply_mode()         # show the correct panel
    return ui
