import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prep import load_clean, NUM, NEIGHBOURS

os.makedirs('results', exist_ok=True)
df = load_clean()

print(df.describe().round(2))
print('class share:')
print(df['label'].value_counts(normalize=True).round(3))
print('yield per crop:')
print(df.groupby('Item')['yield'].describe().round(0))
print('correlations:')
print(df[NUM + ['yield']].corr().round(3))
print('rows per neighbour country:')
print(df[df['Area'].isin(NEIGHBOURS)]['Area'].value_counts())

df['label'].value_counts().sort_index().plot.bar()
plt.title('Class balance (1 = at risk)')
plt.savefig('results/eda_class_balance.png', dpi=150)
plt.close('all')

for col, name in [('average_rain_fall_mm_per_year', 'rain'), ('avg_temp', 'temp'), ('pesticides_tonnes', 'pesticides')]:
    plt.scatter(df[col], df['yield'], s=3, alpha=0.3)
    plt.xlabel(col)
    plt.ylabel('yield (hg/ha)')
    plt.title(f'{name} vs yield')
    plt.savefig(f'results/eda_{name}_vs_yield.png', dpi=150)
    plt.close('all')

df.boxplot(column='yield', by='Item', rot=75, figsize=(9, 6))
plt.title('Yield by crop (why a per-crop label is needed)')
plt.suptitle('')
plt.tight_layout()
plt.savefig('results/eda_yield_by_crop.png', dpi=150)
plt.close('all')
print('plots saved in results/')