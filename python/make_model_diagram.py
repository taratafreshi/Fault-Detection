"""Draws the baseline, CNN and MLP diagrams for the report (figures/model_diagrams.png)."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = sys.argv[1] if len(sys.argv) > 1 else 'figures/model_diagrams.png'
TEAL, TEALF = '#0F6E56', '#E1F5EE'
CORAL, CORALF = '#993C1D', '#FAECE7'
GRAY, GRAYF = '#444441', '#F1EFE8'

fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(-13, 42); ax.axis('off')

def box(x, y, w, h, title, sub, edge, face, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.8',
                                lw=1.1, ec=edge, fc=face))
    ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=fs,
            fontweight='bold', color=edge)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha='center', va='center', fontsize=fs - 1.5, color=edge)

def arrow(x1, y1, x2, y2, c=GRAY):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', lw=1.1, color=c, mutation_scale=11))

# ---------------- baseline (top row) ----------------
ax.text(1, 40.3, '(a) Baseline: rule-based relay logic (no learning; 3 settings tuned on training data)',
        fontsize=10, fontweight='bold', color=CORAL)
yb, hb = 27, 10
bx = [(1, 15, 'Window', '6 x 333 (pu)'),
      (19, 22, 'Phase RMS + 3I$_0$ RMS', 'over last $H$ samples'),
      (44, 22, 'Over pickup?', 'phase $I_{rms}$ > pickup'),
      (69, 18, '3I$_0$ > threshold?', 'ground involved'),
      (90, 19, 'Fault type', 'lookup: e.g. A+G $\\rightarrow$ AG')]
for i, (x, w, t, s) in enumerate(bx):
    box(x, yb, w, hb, t, s, CORAL, CORALF)
    if i:
        px, pw = bx[i - 1][0], bx[i - 1][1]
        arrow(px + pw + 0.2, yb + hb / 2, x - 0.2, yb + hb / 2, CORAL)

# ---------------- CNN (bottom row) ----------------
ax.text(1, 22.3, '(b) Primary model: 1-D CNN (393,963 trainable parameters)',
        fontsize=10, fontweight='bold', color=TEAL)
yc = 3
blocks = [(1, 11, 16, 'Input', '6 x 333\nVa..c, Ia..c'),
          (14, 11, 16, 'Compress', 'sign(x)log(1+|x|)'),
          (27, 14, 15, 'Conv 1', '32 filters, k=7\nBN, ReLU, pool 2\n$\\rightarrow$ 32 x 166'),
          (43, 14, 13, 'Conv 2', '64 filters, k=7\nBN, ReLU, pool 2\n$\\rightarrow$ 64 x 83'),
          (59, 14, 11, 'Conv 3', '128 filters, k=5\nBN, ReLU, pool 2\n$\\rightarrow$ 128 x 41'),
          (75, 14, 9, 'FC 64', 'flatten 5248\nReLU, dropout 0.3'),
          (91, 18, 9, 'FC 11', 'logits -> softmax\n(NONE + 10 faults)')]
for i, (x, w, h, t, s) in enumerate(blocks):
    ymid = yc + 8
    ax.add_patch(FancyBboxPatch((x, ymid - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.8',
                                lw=1.1, ec=TEAL, fc=TEALF))
    ax.text(x + w / 2, ymid + h / 2 - 2.2, t, ha='center', va='center', fontsize=9,
            fontweight='bold', color=TEAL)
    ax.text(x + w / 2, ymid - 1.2, s, ha='center', va='center', fontsize=7.2, color=TEAL,
            linespacing=1.25)
    if i:
        px, pw = blocks[i - 1][0], blocks[i - 1][1]
        arrow(px + pw + 0.2, ymid, x - 0.2, ymid, TEAL)

# ---------------- MLP (comparison model) ----------------
BLUE, BLUEF = '#2F855A', '#E6F4EA'
ax.text(1, -1.2, '(c) Comparison model: MLP, no convolutions (546,059 trainable parameters)',
        fontsize=10, fontweight='bold', color=BLUE)
ym, hm = -12, 8
mb = [(1, 11, 'Input', '6 x 333'), (14, 13, 'Compress', 'sign(x)log(1+|x|)'),
      (29, 13, 'Flatten', '1998 numbers'), (44, 17, 'FC 256', 'ReLU, dropout 0.3'),
      (63, 17, 'FC 128', 'ReLU, dropout 0.3'), (82, 18, 'FC 11', 'logits -> softmax')]
for i, (x, w, t, sub) in enumerate(mb):
    box(x, ym, w, hm, t, sub, BLUE, BLUEF)
    if i:
        px, pw = mb[i - 1][0], mb[i - 1][1]
        arrow(px + pw + 0.2, ym + hm / 2, x - 0.2, ym + hm / 2, BLUE)

plt.savefig(out, bbox_inches='tight', pad_inches=0.03, facecolor='white')
print('saved', out)
