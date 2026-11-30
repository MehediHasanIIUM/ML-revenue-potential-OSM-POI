import pandas as pd

# Load datasets
hies = pd.read_parquet('https://storage.dosm.gov.my/hies/hies_district.parquet')
pop = pd.read_parquet('https://storage.dosm.gov.my/population/population_district.parquet')

# Convert dates
hies['date'] = pd.to_datetime(hies['date'])
pop['date'] = pd.to_datetime(pop['date'])

# Filter 2020-2025 range
hies = hies[hies['date'].dt.year.between(2020, 2025)].copy()
pop = pop[pop['date'].dt.year.between(2020, 2025)].copy()

# Aggregate population to district-date totals
pop_total = (pop.groupby(['state', 'district', 'date'], as_index=False)['population']
               .sum()
               .rename(columns={'population': 'total_population'}))

# Merge on common keys (inner join = keep ONLY real HIES data)
merged = pd.merge(
    hies[['date', 'state', 'district', 'income_mean', 'expenditure_mean', 'gini', 'poverty']],
    pop_total,
    on=['state', 'district', 'date'],
    how='inner'
)

# Final column order
final = merged[[
    'date',
    'state',
    'district',
    'income_mean',
    'expenditure_mean',
    'gini',
    'poverty',
    'total_population'
]].sort_values(['date', 'state', 'district']).reset_index(drop=True)

# Save to CSV
final.to_csv('malaysia_district_hies_2022.csv', index=False)

print(f"✅ Saved {len(final):,} rows to 'malaysia_district_hies_2022.csv'")
print("\nFirst 5 rows:")
print(final.head().to_string(index=False))