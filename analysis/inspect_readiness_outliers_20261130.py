import os
import pandas as pd
import numpy as np

directory = 'results'
prefix = 'lstm_mopso_integrated_readiness_rerun_20261130_'

frames = []

for seed in range(47, 57):
    path = os.path.join(
        directory, f'{prefix}integrated_scenario{seed}.csv'
    )
    d = pd.read_csv(path)
    d['Seed'] = seed
    frames.append(d)

all_data = pd.concat(frames, ignore_index=True)

print('\n=== START ERROR DISTRIBUTION ===')
x = all_data['StartError'].dropna()

print(x.describe(
    percentiles=[.50, .90, .95, .99]
).to_string())

print('\n=== EXTREME ERROR COUNTS ===')
for threshold in [50, 100, 200, 500, 1000]:
    print(
        f'Absolute StartError > {threshold:4}: '
        f'{(x.abs() > threshold).sum()}'
    )

print('\n=== PER-SEED EXTREMES ===')
per_seed = all_data.groupby('Seed')['StartError'].agg(
    Mean='mean',
    MAE=lambda v: v.abs().mean(),
    RMSE=lambda v: np.sqrt(np.mean(v ** 2)),
    Min='min',
    Max='max'
)
print(per_seed.to_string(float_format=lambda v: f'{v:.3f}'))

columns = [
    'Seed', 'TaskID', 'TimeIndex', 'VMID', 'Status',
    'ArrivalTime', 'StartTime', 'EstimatedStart',
    'StartError', 'FinishTime', 'EstimatedFinish',
    'FinishError', 'TaskLength',
    'EstimatedQueueWait', 'ActualDcQueueWait',
    'ObservedStartMinusArrival'
]

outliers = all_data.loc[
    all_data['StartError'].abs().nlargest(25).index,
    columns
].copy()

outliers['AbsoluteStartError'] = outliers['StartError'].abs()
outliers = outliers.sort_values(
    'AbsoluteStartError', ascending=False
)

print('\n=== TOP 25 ABSOLUTE START ERRORS ===')
print(outliers.to_string(
    index=False, float_format=lambda v: f'{v:.3f}'
))

outliers.to_csv(
    os.path.join(directory, 'readiness_rerun_top25_outliers_20261130.csv'),
    index=False
)

print('\nSaved: results\\readiness_rerun_top25_outliers_20261130.csv')