import os
import math
import pandas as pd
import numpy as np

directory = 'results'
prefix = 'lstm_mopso_integrated_readiness_rerun_20261130_'
policies = ['baseline', 'lstm_only', 'mopso_only', 'integrated']
seeds = list(range(47, 57))

rows = []

for seed in seeds:
    for policy in policies:
        path = os.path.join(
            directory, f'{prefix}{policy}_scenario{seed}.csv'
        )
        d = pd.read_csv(path)
        rows.append({
            'Policy': policy,
            'Seed': seed,
            'MeanResponseTime': d['ResponseTime'].mean(),
            'Makespan': d['FinishTime'].max(),
            'Tasks': len(d)
        })

runs = pd.DataFrame(rows)

summary = runs.groupby('Policy').agg(
    MeanResponseTime=('MeanResponseTime', 'mean'),
    SDResponseTime=('MeanResponseTime', 'std'),
    MeanMakespan=('Makespan', 'mean'),
    SDMakespan=('Makespan', 'std')
).reindex(policies)

print('\n=== POLICY SUMMARY ===')
print(summary.to_string(float_format=lambda x: f'{x:.6f}'))

summary.to_csv(
    os.path.join(directory, 'readiness_rerun_policy_summary_20261130.csv')
)

tcrit = 2.262157
paired_rows = []

for other in ['baseline', 'lstm_only', 'mopso_only']:
    for metric in ['MeanResponseTime', 'Makespan']:
        wide = runs.pivot(
            index='Seed', columns='Policy', values=metric
        )
        diff = wide['integrated'] - wide[other]
        mean = diff.mean()
        sd = diff.std(ddof=1)
        margin = tcrit * sd / math.sqrt(len(diff))

        paired_rows.append({
            'Comparison': f'integrated - {other}',
            'Metric': metric,
            'N_pairs': len(diff),
            'MeanDifference': mean,
            'SD_Difference': sd,
            'CI95_Lower': mean - margin,
            'CI95_Upper': mean + margin,
            'CI_Includes_Zero': mean - margin <= 0 <= mean + margin
        })

paired = pd.DataFrame(paired_rows)

print('\n=== PAIRED DIFFERENCES ===')
print(paired.to_string(index=False, float_format=lambda x: f'{x:.6f}'))

paired.to_csv(
    os.path.join(directory, 'readiness_rerun_paired_CI_20261130.csv'),
    index=False
)

errors = []

for seed in seeds:
    path = os.path.join(
        directory, f'{prefix}integrated_scenario{seed}.csv'
    )
    d = pd.read_csv(path)

    for col in ['StartError', 'FinishError']:
        x = d[col].dropna().to_numpy(dtype=float)

        errors.append({
            'Seed': seed,
            'ErrorType': col,
            'N': len(x),
            'Bias': np.mean(x),
            'MAE': np.mean(np.abs(x)),
            'RMSE': np.sqrt(np.mean(x * x)),
            'MedianAbsoluteError': np.median(np.abs(x)),
            'P90AbsoluteError': np.quantile(np.abs(x), 0.90)
        })

err = pd.DataFrame(errors)

print('\n=== INTEGRATED READINESS: PER-SEED ===')
print(err.to_string(index=False, float_format=lambda x: f'{x:.6f}'))

overall = []

for col in ['StartError', 'FinishError']:
    values = []

    for seed in seeds:
        path = os.path.join(
            directory, f'{prefix}integrated_scenario{seed}.csv'
        )
        d = pd.read_csv(path)
        values.extend(d[col].dropna().astype(float).tolist())

    x = np.array(values)

    overall.append({
        'ErrorType': col,
        'N_cloudlets': len(x),
        'Bias': np.mean(x),
        'MAE': np.mean(np.abs(x)),
        'RMSE': np.sqrt(np.mean(x * x)),
        'MedianAbsoluteError': np.median(np.abs(x)),
        'P90AbsoluteError': np.quantile(np.abs(x), 0.90)
    })

overall = pd.DataFrame(overall)

print('\n=== INTEGRATED READINESS: POOLED ===')
print(overall.to_string(index=False, float_format=lambda x: f'{x:.6f}'))

err.to_csv(
    os.path.join(
        directory, 'readiness_rerun_integrated_errors_by_seed_20261130.csv'
    ),
    index=False
)

overall.to_csv(
    os.path.join(
        directory, 'readiness_rerun_integrated_errors_pooled_20261130.csv'
    ),
    index=False
)

print('\nREPORT FILES CREATED IN results')