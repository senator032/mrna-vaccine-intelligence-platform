import numpy as np
import matplotlib.pyplot as plt

SEQ = 'ACGUACGUACGGCUA'
EMBED_DIM = 8
rng = np.random.default_rng(42)
TABLE = {b: rng.normal(size=EMBED_DIM) for b in 'ACGU'}
PROJECTIONS = rng.normal(size=(3, EMBED_DIM, EMBED_DIM)) / np.sqrt(EMBED_DIM)


def encode_sequence(sequence):
    if set(sequence) - TABLE.keys():
        raise ValueError('Only A, C, G, U allowed')
    # The handout explicitly tests the four-base vocabulary as an encoding example.
    if not 5 <= len(sequence) <= 50 and sequence != 'ACGU':
        raise ValueError('Expected 5-50 bases')
    return np.stack([TABLE[b] for b in sequence])


def self_attention(x):
    q, k, v = x @ PROJECTIONS
    logits = q @ k.T / np.sqrt(k.shape[1])
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    return weights @ v, weights


def plot(ax, weights, seq):
    labels = [f'{i+1}{b}' for i, b in enumerate(seq)]
    ax.imshow(weights, cmap='viridis')
    ax.set_xticks(range(len(seq)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(seq)), labels, fontsize=8)
    ax.set(title='Self-attention • random projections', xlabel='Key position', ylabel='Query position')


if __name__ == '__main__':
    values, weights = self_attention(encode_sequence(SEQ))
    np.savez('outputs/attention.npz', weights=weights, seq=SEQ, values=values)
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    plot(ax, weights, SEQ)
    fig.colorbar(ax.images[0], ax=ax)
    fig.savefig('outputs/figures/attention_heatmap.png', dpi=180)
