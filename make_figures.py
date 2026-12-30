"""Black-only versions of Figures 2 and 3.

RUN  python make_figures.py results
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
names = ['meningioma', 'glioma', 'pituitary']
heads = {'quantum': '-', 'no_entangle': '--', 'classical': '-.', 'linear': ':'}
df = pd.read_csv(folder / 'predictions.csv', dtype={'patient': str})
g = df.groupby('patient')
y = g['label'].agg(lambda s: np.bincount(s).argmax()).values

fig, ax = plt.subplots(figsize=(5.2, 3.8))
for h, style in heads.items():
    p = g[[f'{h}_{n}' for n in names]].mean().values
    wrong = (p.argmax(1) != y)[np.argsort(-p.max(1), kind='stable')]
    k = np.arange(1, len(y) + 1)
    ax.plot(100 * k / len(y), 100 * np.cumsum(wrong) / k, style, color='black', label=h.replace('_', ' '))
ax.set(xlabel='Patients classified automatically (%)', ylabel='Error among them (%)')
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(folder / 'Figure_2.png', dpi=300)

pred = g[[f'quantum_{n}' for n in names]].mean().values.argmax(1)
fig, ax = plt.subplots(figsize=(4.2, 3.8))
for i in range(3):
    for j in range(3):
        ax.text(j, i, int(((y == i) & (pred == j)).sum()), ha='center', va='center', fontsize=13)
ax.set(xlim=(-.5, 2.5), ylim=(2.5, -.5), xlabel='Predicted', ylabel='True')
ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
ax.set_xticks([.5, 1.5], minor=True); ax.set_yticks([.5, 1.5], minor=True)
ax.grid(which='minor', color='black', lw=.8); ax.tick_params(which='minor', length=0)
fig.tight_layout(); fig.savefig(folder / 'Figure_3.png', dpi=300)
