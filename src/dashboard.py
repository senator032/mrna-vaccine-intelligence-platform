import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay
from attention import plot

roc = np.load('outputs/roc.npz')
att = np.load('outputs/attention.npz')
times = np.load('outputs/latency.npy').mean(axis=0)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
RocCurveDisplay.from_predictions(roc['y'], roc['scores'], ax=a, name=str(roc['winner']),
                                 color='#087770', plot_chance_level=True)
a.set_title('Reaction classifier • held-out ROC')
plot(b, att['weights'], str(att['seq']))
bars = c.bar(['Retrieval', 'Local report'], times, color=['#087770', '#203957'], width=.55)
c.bar_label(bars, fmt='%.4f', padding=4)
c.set(ylim=(0, max(times)*1.2), ylabel='Seconds', title='Mean latency • five cases')
fig.suptitle('mRNA-VIP   /   Student engineering project — not clinical guidance', fontsize=15)
fig.savefig('outputs/figures/dashboard.png', dpi=180)
