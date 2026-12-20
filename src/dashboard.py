import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from attention import plot

roc = np.load('outputs/roc.npz')
att = np.load('outputs/attention.npz')
times = np.load('outputs/latency.npy').mean(axis=0)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
fpr, tpr, _ = roc_curve(roc['y'], roc['scores'])
a.plot(fpr, tpr, color='#087770', label=f"{roc['winner']} • AUC {auc(fpr,tpr):.3f}")
a.plot([0,1],[0,1], '--', color='gray')
a.set(xlabel='False positive rate', ylabel='True positive rate')
a.legend()
a.set_title('Reaction classifier • held-out ROC')
plot(b, att['weights'], str(att['seq']))
bars = c.bar(['Retrieval', 'Local report'], times, color=['#087770', '#203957'], width=.55)
c.bar_label(bars, fmt='%.4f', padding=4)
c.set(ylim=(0, max(times)*1.2), ylabel='Seconds', title='Mean latency • five cases')
fig.suptitle('mRNA-VIP   /   Student engineering project — not clinical guidance', fontsize=15)
fig.savefig('outputs/figures/dashboard.png', dpi=180)

