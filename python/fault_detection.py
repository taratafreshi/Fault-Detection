"""fault_detection.py - 1-D CNN vs MLP vs relay-rule baseline for power-system fault classification.

Usage (from the repo root):  python python/fault_detection.py --dir . --epochs 15
Reads data/train_*.mat (and data/newfeeder_*.mat, data/arc_*.mat if present), made by
matlab/fault_data_gen.m and matlab/arc_data_gen.m.
Writes figures/*.png, results.json, fault_cnn.pt and fault_mlp.pt into --dir.
"""
import matplotlib
matplotlib.use('Agg')
import os, glob, json, time
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ---- where your files are (edit PROJECT_DIR if you used a different folder) ----
import argparse
parser = argparse.ArgumentParser(description='Train and evaluate the fault-detection CNN and relay baseline.')
parser.add_argument('--dir', default='.', help='project folder that contains data/train_*.mat (figures and results are written here too)')
parser.add_argument('--epochs', type=int, default=15)
parser.add_argument('--eval-only', action='store_true', help='load the saved fault_cnn.pt / fault_mlp.pt instead of training')
args = parser.parse_args()
PROJECT_DIR = args.dir
os.environ.setdefault('FAULT_EPOCHS', str(args.epochs))
REUSE_SAVED_MODELS = args.eval_only

TRAIN_FILES      = sorted(glob.glob(os.path.join(PROJECT_DIR, 'data', 'train_*.mat')))
NEW_FEEDER_FILES = sorted(glob.glob(os.path.join(PROJECT_DIR, 'data', 'newfeeder_*.mat')))
ARC_FILES        = sorted(glob.glob(os.path.join(PROJECT_DIR, 'data', 'arc_*.mat')))
assert TRAIN_FILES, f'No data/train_*.mat files found in {PROJECT_DIR}'
FIG_DIR         = os.path.join(PROJECT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
RESULTS_PATH    = os.path.join(PROJECT_DIR, 'results.json')
OLD_RESULTS     = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else {}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(0); np.random.seed(0)
print('Device:', device, '|', len(TRAIN_FILES), 'training files,', len(NEW_FEEDER_FILES),
      'new-feeder files,', len(ARC_FILES), 'arcing-fault files')

# ---- settings (match the proposal) ----
WIN       = 333            # one 60 Hz cycle at 20 kHz
STEP      = 21             # sliding-window step (samples)
MIN_POST  = 42             # fault label needs >= 1/8 cycle of the window after inception
TRAIN_SNR = (20, 40)       # random noise level during training (dB)
TEST_SNRS = [None, 40, 30, 20]   # None = clean
EPOCHS    = int(os.environ.get('FAULT_EPOCHS', 15))
BATCH     = 256
LR        = 1e-3

V_BASE = 27.6e3 * np.sqrt(2) / np.sqrt(3)                           # 22.5 kV peak phase voltage
I_BASE = np.hypot(5e6, 1.5e6) / (np.sqrt(3) * 27.6e3) * np.sqrt(2)  # ~154 A peak load current

# consistent colours for every figure
C_CNN, C_RELAY, C_MLP = '#2b6cb0', '#c05621', '#2f855a'
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3, 'font.size': 10})
def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=200, bbox_inches='tight')
    plt.show()

def load_runs(files):
    # Read the per-class .mat files from fault_data_gen.m; return per-unit signals, labels, run info.
    Xs, ys, metas = [], [], []
    for path in files:
        m = sio.loadmat(path, squeeze_me=True)
        X = np.asarray(m['Xarr'], dtype=np.float32)
        if X.ndim == 2:                      # a file with one run gets squeezed to 2-D
            X = X[None]
        Xs.append(X)
        ys.append(np.atleast_1d(m['y']).astype(int) - 1)       # MATLAB labels start at 1
        metas.append(np.atleast_2d(m['meta']).astype(float))
        names = [str(s) for s in np.atleast_1d(m['classNames'])]
    X = np.concatenate(Xs)
    X[:, :3] /= V_BASE                       # Va Vb Vc -> per unit
    X[:, 3:] /= I_BASE                       # Ia Ib Ic -> per unit
    return X, np.concatenate(ys), np.concatenate(metas), names

X_all, y_run, meta, CLASS_NAMES = load_runs(TRAIN_FILES)
N_CLASSES = len(CLASS_NAMES)
NONE_ID   = CLASS_NAMES.index('NONE')
RF        = meta[:, 1]                    # fault resistance of each run (ohm)
FAULT_IDX = meta[:, 6].astype(int)        # sample where the fault starts in each run
print(f'{len(y_run)} simulation runs; each run is {X_all.shape[1]} channels x {X_all.shape[2]} samples')
print('Runs per class:', {n: int((y_run == i).sum()) for i, n in enumerate(CLASS_NAMES)})

def split_runs(y, seed=1000, frac=(0.70, 0.15)):
    # 70/15/15 split by simulation run (stratified by class), so windows from
    # one run never appear in two splits.
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for c in np.unique(y):
        runs = rng.permutation(np.where(y == c)[0])
        a, b = int(frac[0] * len(runs)), int((frac[0] + frac[1]) * len(runs))
        parts[0].extend(runs[:a]); parts[1].extend(runs[a:b]); parts[2].extend(runs[b:])
    return [np.sort(np.array(p, dtype=int)) for p in parts]

def make_windows(runs, y, fault_idx, n_samples, seed=0, balance=True, min_post=MIN_POST):
    # Every (run, start sample, label) window. Windows ending before the fault are
    # NONE, windows with >= min_post samples (1/8 cycle) after inception get the fault
    # type, windows in between are ambiguous and dropped. NONE is subsampled to balance classes.
    rows = []
    for r in runs:
        for s in range(0, n_samples - WIN + 1, STEP):
            if y[r] == NONE_ID:
                rows.append((r, s, NONE_ID)); continue
            post = s + WIN - fault_idx[r]          # samples of this window after inception
            if post <= 0:
                rows.append((r, s, NONE_ID))
            elif post >= min_post:
                rows.append((r, s, y[r]))
    rows = np.array(rows, dtype=np.int64)
    if balance:
        rng = np.random.default_rng(seed)
        counts = np.bincount(rows[:, 2], minlength=N_CLASSES)
        target = int(np.mean([counts[c] for c in range(N_CLASSES) if c != NONE_ID]))
        none = np.where(rows[:, 2] == NONE_ID)[0]
        if len(none) > target:
            rows = np.delete(rows, rng.choice(none, len(none) - target, replace=False), axis=0)
    return rows

n_samples = X_all.shape[2]
train_runs, val_runs, test_runs = split_runs(y_run)
train_rows = make_windows(train_runs, y_run, FAULT_IDX, n_samples, seed=1)
val_rows   = make_windows(val_runs,   y_run, FAULT_IDX, n_samples, seed=2)
test_rows  = make_windows(test_runs,  y_run, FAULT_IDX, n_samples, seed=3)

X_t = torch.from_numpy(X_all)            # stays on the CPU; batches are cut out on the fly
CH, AR = torch.arange(6), torch.arange(WIN)

def get_windows(rows, snr_db=None, snr_range=None, gen=None):
    # Cut the windows out of the runs and add white Gaussian noise at a given SNR (dB).
    r = torch.as_tensor(rows[:, 0]); s = torch.as_tensor(rows[:, 1])
    w = X_t[r[:, None, None], CH[None, :, None], s[:, None, None] + AR[None, None, :]]
    if snr_db is None and snr_range is None:
        return w
    if snr_range is not None:
        snr = torch.empty(len(rows), 1, 1).uniform_(*snr_range, generator=gen)
    else:
        snr = torch.full((len(rows), 1, 1), float(snr_db))
    power = w.pow(2).mean(dim=2, keepdim=True)          # power of each channel
    return w + torch.randn(w.shape, generator=gen) * torch.sqrt(power / 10 ** (snr / 10))

# ---- dataset statistics ----
stats = {}
print(f"{'class':6s}{'train':>8s}{'val':>8s}{'test':>8s}")
for i, name in enumerate(CLASS_NAMES):
    stats[name] = [int((rows[:, 2] == i).sum()) for rows in (train_rows, val_rows, test_rows)]
    print(f'{name:6s}' + ''.join(f'{v:8d}' for v in stats[name]))
tot = [len(train_rows), len(val_rows), len(test_rows)]
print(f"{'total':6s}" + ''.join(f'{v:8d}' for v in tot))
print('Runs per split (train/val/test):', len(train_runs), len(val_runs), len(test_runs))

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].bar(CLASS_NAMES, [stats[n][0] for n in CLASS_NAMES], color=C_CNN)
ax[0].set_title('Training windows per class'); ax[0].set_ylabel('windows')
ax[0].tick_params(axis='x', rotation=45); ax[0].grid(axis='x', visible=False)
fault_runs = y_run != NONE_ID
ax[1].hist(RF[fault_runs], bins=np.geomspace(0.01, 500, 25), color=C_CNN)
ax[1].set_xscale('log'); ax[1].set_xlabel('fault resistance $R_f$ ($\\Omega$)')
ax[1].set_ylabel('runs'); ax[1].set_title('Fault resistance of the fault runs')
savefig('data_stats.png')

# ---- one cleaned training example: clean vs 25 dB noise ----
cand = np.where((train_rows[:, 2] == CLASS_NAMES.index('AG')) &
                (train_rows[:, 1] + WIN - FAULT_IDX[train_rows[:, 0]] > 150))[0]
ex = train_rows[cand[np.argmin(np.abs(np.log10(RF[train_rows[cand, 0]]) - 1))]][None]   # R_f near 10 ohm
clean = get_windows(ex)[0].numpy()
noisy = get_windows(ex, snr_db=25, gen=torch.Generator().manual_seed(0))[0].numpy()
t_ms = np.arange(WIN) / 20.0
inc = FAULT_IDX[ex[0, 0]] - ex[0, 1]                   # fault inception inside the window

fig, ax = plt.subplots(2, 2, figsize=(9, 3.6), sharex=True)
for j, (sig, title) in enumerate(((clean, 'clean'), (noisy, 'with 25 dB noise'))):
    ax[0, j].plot(t_ms, sig[:3].T); ax[0, j].set_title(f'Voltages ({title})')
    ax[1, j].plot(t_ms, sig[3:].T); ax[1, j].set_title(f'Currents ({title})')
    for a in ax[:, j]:
        a.axvline(inc / 20.0, color='k', ls='--', lw=0.8)
ax[0, 0].set_ylabel('V (pu)'); ax[1, 0].set_ylabel('I (pu)')
ax[1, 0].set_xlabel('time in window (ms)'); ax[1, 1].set_xlabel('time in window (ms)')
ax[0, 0].legend(['a', 'b', 'c'], loc='lower left', ncol=3, fontsize=8)
fig.suptitle(f'One training window: AG fault, $R_f$ = {RF[ex[0, 0]]:.1f} $\\Omega$ (dashed = fault starts)')
savefig('example_window.png')

XG = np.array([CLASS_NAMES.index(p + 'G') for p in 'ABC'])

def build_lut():
    # (phases over pickup as bits A=1 B=2 C=4, ground flag) -> class; -1 = decide by largest current
    lut = np.full((8, 2), -1)
    lut[0, 0] = NONE_ID
    for g in (0, 1):
        for b, p in ((1, 'A'), (2, 'B'), (4, 'C')):
            lut[b, g] = CLASS_NAMES.index(p + 'G')   # one phase over pickup -> ground fault
        for b, p in ((3, 'AB'), (6, 'BC'), (5, 'CA')):
            lut[b, g] = CLASS_NAMES.index(p + ('G' if g else ''))
        lut[7, g] = CLASS_NAMES.index('ABC')
    return lut
LUT = build_lut()

def relay_features(w, H):
    I = w[:, 3:6, -H:]
    irms = np.sqrt((I ** 2).mean(axis=2))              # phase-current RMS (pu)
    i0 = np.sqrt((I.sum(axis=1) ** 2).mean(axis=1))    # 3I0 RMS (pu)
    return irms, i0

def relay_predict(irms, i0, pickup, ground):
    over = irms > pickup
    bits = over[:, 0] * 1 + over[:, 1] * 2 + over[:, 2] * 4
    pred = LUT[bits, (i0 > ground).astype(int)]
    only_ground = pred < 0                              # only 3I0 picked up: faulted phase = largest current
    pred[only_ground] = XG[irms[only_ground].argmax(axis=1)]
    return pred

rng = np.random.default_rng(0)
tune_rows = train_rows[rng.choice(len(train_rows), min(20000, len(train_rows)), replace=False)]
w_tune = get_windows(tune_rows, snr_range=TRAIN_SNR, gen=torch.Generator().manual_seed(0)).numpy()
best_acc, RELAY = -1, None
t0 = time.time()
for H in (42, 83, 167, 333):
    irms, i0 = relay_features(w_tune, H)
    for pickup in np.round(np.linspace(0.8, 5.0, 43), 2):
        for ground in np.geomspace(0.005, 10.0, 45):
            acc = (relay_predict(irms, i0, pickup, ground) == tune_rows[:, 2]).mean()
            if acc > best_acc:
                best_acc, RELAY = acc, dict(H=int(H), pickup=float(pickup), ground=float(ground))
best_acc_relay = best_acc
print(f'Tuned in {time.time() - t0:.0f} s. Best relay settings: {RELAY}  (train accuracy {best_acc:.3f})')

class FaultCNN(nn.Module):
    # 6 x 333 window (Va Vb Vc Ia Ib Ic, one cycle) -> 11 class scores
    def __init__(self, n_classes=11):
        super().__init__()
        def block(c_in, c_out, k):
            return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2),
                                 nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(block(6, 32, 7),      # 333 -> 166
                                      block(32, 64, 7),     # 166 -> 83
                                      block(64, 128, 5))    #  83 -> 41
        self.fc1 = nn.Linear(128 * 41, 64)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = torch.sign(x) * torch.log1p(x.abs())    # fault currents span ~1-50 pu: compress the range
        x = torch.flatten(self.features(x), 1)
        x = self.drop(torch.relu(self.fc1(x)))
        return self.fc2(x)                          # raw logits (CrossEntropyLoss applies softmax)

model = FaultCNN(N_CLASSES).to(device)
N_PARAMS = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f'Trainable parameters: {N_PARAMS:,}')

def evaluate(model, rows, snr_db=None, snr_range=None, seed=0, batch=1024):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    crit = nn.CrossEntropyLoss(reduction='sum')
    loss_sum, preds = 0.0, []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            rb = rows[i:i + batch]
            out = model(get_windows(rb, snr_db, snr_range, gen).to(device))
            loss_sum += crit(out, torch.as_tensor(rb[:, 2]).to(device)).item()
            preds.append(out.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    return (preds == rows[:, 2]).mean(), loss_sum / len(rows), preds

def train(model, epochs=EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(0)
    hist = {k: [] for k in ('train_loss', 'train_acc', 'val_loss', 'val_acc')}
    best_acc, best_state = -1.0, None
    n_iter = max(1, len(train_rows) // BATCH)
    for ep in range(epochs):
        model.train(); t0 = time.time()
        perm = np.random.permutation(len(train_rows))
        tl, tc, n = 0.0, 0, 0
        for it in range(n_iter):
            rb = train_rows[perm[it * BATCH:(it + 1) * BATCH]]
            xb = get_windows(rb, snr_range=TRAIN_SNR, gen=gen).to(device)
            yb = torch.as_tensor(rb[:, 2]).to(device)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(rb); tc += (out.argmax(1) == yb).sum().item(); n += len(rb)
        va, vl, _ = evaluate(model, val_rows, snr_range=TRAIN_SNR, seed=1)
        for k, v in zip(hist, (tl / n, tc / n, vl, va)):
            hist[k].append(v)
        if va > best_acc:
            best_acc, best_state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'epoch {ep + 1:2d} | train loss {tl / n:.3f} acc {tc / n:.3f} | '
              f'val loss {vl:.3f} acc {va:.3f} | {time.time() - t0:.0f} s')
    model.load_state_dict(best_state)
    print(f'Kept the epoch with the best validation accuracy ({best_acc:.3f})')
    return hist

CKPT = os.path.join(PROJECT_DIR, 'fault_cnn.pt')
if REUSE_SAVED_MODELS and os.path.exists(CKPT) and 'history' in OLD_RESULTS:
    # re-evaluate the saved model without retraining
    model.load_state_dict(torch.load(CKPT, map_location=device))
    hist = OLD_RESULTS['history']
    print('Loaded the saved CNN from', CKPT)
else:
    hist = train(model)
    torch.save(model.state_dict(), CKPT)

ep = np.arange(1, len(hist['train_loss']) + 1)
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(ep, hist['train_loss'], label='train'); ax[0].plot(ep, hist['val_loss'], label='validation')
ax[0].set_title('Loss'); ax[0].set_xlabel('epoch'); ax[0].legend()
ax[1].plot(ep, hist['train_acc'], label='train'); ax[1].plot(ep, hist['val_acc'], label='validation')
ax[1].set_title('Accuracy'); ax[1].set_xlabel('epoch'); ax[1].legend()
savefig('learning_curves.png')

def predict_both(model, rows, snr_db=None, seed=0, batch=1024):
    # Same noisy windows go to the CNN and to the relay rules.
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    pc, pr = [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            xb = get_windows(rows[i:i + batch], snr_db=snr_db, gen=gen)
            pc.append(model(xb.to(device)).argmax(1).cpu().numpy())
            irms, i0 = relay_features(xb.numpy(), RELAY['H'])
            pr.append(relay_predict(irms, i0, RELAY['pickup'], RELAY['ground']))
    return np.concatenate(pc), np.concatenate(pr)

def summary(true, pred):
    fault = true != NONE_ID
    return dict(accuracy=float((pred == true).mean()),
                missed_fault=float((pred[fault] == NONE_ID).mean()) if fault.any() else float('nan'),
                false_alarm=float((pred[~fault] != NONE_ID).mean()) if (~fault).any() else float('nan'))

results = {'n_params': N_PARAMS, 'relay_settings': RELAY, 'relay_train_acc': float(best_acc_relay),
           'windows': stats, 'runs_per_split': [len(train_runs), len(val_runs), len(test_runs)],
           'history': hist, 'epochs': EPOCHS, 'test': {}}
preds = {}
y_test = test_rows[:, 2]
print(f"{'noise':>7s} | {'CNN acc':>8s} {'missed':>7s} {'false':>7s} | {'relay acc':>9s} {'missed':>7s} {'false':>7s}")
for snr in TEST_SNRS:
    key = 'clean' if snr is None else f'{snr} dB'
    pc, pr = predict_both(model, test_rows, snr, seed=100 + (snr or 0))
    preds[key] = (pc, pr)
    results['test'][key] = {'cnn': summary(y_test, pc), 'relay': summary(y_test, pr)}
    c, r = results['test'][key]['cnn'], results['test'][key]['relay']
    print(f"{key:>7s} | {c['accuracy']:8.3f} {c['missed_fault']:7.3f} {c['false_alarm']:7.3f} | "
          f"{r['accuracy']:9.3f} {r['missed_fault']:7.3f} {r['false_alarm']:7.3f}")

# ---- accuracy vs noise and vs fault resistance (30 dB) ----
keys = list(preds)
pc, pr = preds['30 dB']
fault = y_test != NONE_ID
rf_test = RF[test_rows[:, 0]]
edges = np.array([0.01, 1, 10, 50, 100, 250, 500])
labels = ['<1', '1-10', '10-50', '50-100', '100-250', '250-500']
b = np.clip(np.digitize(rf_test, edges) - 1, 0, len(labels) - 1)

def by_bin(ok):
    return [ok[fault & (b == k)].mean() if (fault & (b == k)).any() else np.nan for k in range(len(labels))]
acc_rf = {'cnn': by_bin(pc == y_test), 'relay': by_bin(pr == y_test)}
det_rf = {'cnn': by_bin(pc != NONE_ID), 'relay': by_bin(pr != NONE_ID)}
results['by_rf_30dB'] = {'bins_ohm': labels, 'accuracy': acc_rf, 'detection': det_rf}

fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
x = np.arange(len(keys))
ax[0].plot(x, [results['test'][k]['cnn']['accuracy'] for k in keys], 'o-', color=C_CNN, label='1-D CNN')
ax[0].plot(x, [results['test'][k]['relay']['accuracy'] for k in keys], 's--', color=C_RELAY, label='relay rules')
ax[0].set_xticks(x, keys); ax[0].set_ylim(0, 1.02); ax[0].set_title('Test accuracy vs noise')
ax[0].set_xlabel('measurement noise'); ax[0].legend()
xr = np.arange(len(labels))
for j, (d, title) in enumerate(((acc_rf, 'Fault-type accuracy vs $R_f$ (30 dB)'),
                                (det_rf, 'Fault detected vs $R_f$ (30 dB)'))):
    ax[j + 1].plot(xr, d['cnn'], 'o-', color=C_CNN, label='1-D CNN')
    ax[j + 1].plot(xr, d['relay'], 's--', color=C_RELAY, label='relay rules')
    ax[j + 1].set_xticks(xr, labels, rotation=30); ax[j + 1].set_ylim(0, 1.02)
    ax[j + 1].set_xlabel('fault resistance ($\\Omega$)'); ax[j + 1].set_title(title)
ax[1].legend()
savefig('accuracy_noise_rf.png')

# ---- confusion matrices at 30 dB ----
def confusion(true, pred):
    cm = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(cm, (true, pred), 1)
    return cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for a, (p, title) in zip(ax, ((pc, '1-D CNN'), (pr, 'Relay rules'))):
    cm = confusion(y_test, p)
    a.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    a.set_xticks(range(N_CLASSES), CLASS_NAMES, rotation=90); a.set_yticks(range(N_CLASSES), CLASS_NAMES)
    a.set_xlabel('predicted'); a.set_ylabel('true'); a.grid(False)
    a.set_title(f'{title} (30 dB): accuracy {(p == y_test).mean():.2f}')
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j] >= 0.05:
                a.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                       color='white' if cm[i, j] > 0.6 else 'black')
savefig('confusion_30dB.png')

# CNN-only confusion matrix (compact version for the report)
fig, a = plt.subplots(figsize=(4.2, 3.9))
cm = confusion(y_test, pc)
a.imshow(cm, cmap='Blues', vmin=0, vmax=1)
a.set_xticks(range(N_CLASSES), CLASS_NAMES, rotation=90); a.set_yticks(range(N_CLASSES), CLASS_NAMES)
a.set_xlabel('predicted'); a.set_ylabel('true'); a.grid(False)
for i in range(N_CLASSES):
    for j in range(N_CLASSES):
        if cm[i, j] >= 0.05:
            a.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=6,
                   color='white' if cm[i, j] > 0.6 else 'black')
savefig('confusion_cnn_30dB.png')

# ---- qualitative: a high-impedance fault the relay misses, and a CNN mistake ----
def show(ax_v, ax_i, row, title, snr=30, seed=7):
    w = get_windows(row[None], snr_db=snr, gen=torch.Generator().manual_seed(seed))[0].numpy()
    t_ms = np.arange(WIN) / 20.0
    ax_v.plot(t_ms, w[:3].T); ax_i.plot(t_ms, w[3:].T)
    inc = FAULT_IDX[row[0]] - row[1]
    if y_run[row[0]] != NONE_ID and 0 <= inc < WIN:
        for a in (ax_v, ax_i):
            a.axvline(inc / 20.0, color='k', ls='--', lw=0.8)
    ax_v.set_title(title, fontsize=9); ax_v.set_ylabel('V (pu)'); ax_i.set_ylabel('I (pu)')
    ax_i.set_xlabel('time in window (ms)')
    ax_i.legend(['a', 'b', 'c'], loc='lower left', ncol=3, fontsize=7)

hif = np.where(fault & (rf_test > 100) & (pr == NONE_ID) & (pc == y_test))[0]
wrong = np.where(pc != y_test)[0]
fig, ax = plt.subplots(2, 2, figsize=(10, 4.6), sharex=True)
if len(hif):
    i = hif[len(hif) // 2]; r = test_rows[i]
    show(ax[0, 0], ax[1, 0], r, f'True {CLASS_NAMES[r[2]]}, $R_f$ = {RF[r[0]]:.0f} $\\Omega$ | '
         f'CNN: {CLASS_NAMES[pc[i]]}, relay: {CLASS_NAMES[pr[i]]}')
if len(wrong):
    i = wrong[len(wrong) // 2]; r = test_rows[i]
    show(ax[0, 1], ax[1, 1], r, f'True {CLASS_NAMES[r[2]]}, $R_f$ = {RF[r[0]]:.0f} $\\Omega$ | '
         f'CNN: {CLASS_NAMES[pc[i]]}, relay: {CLASS_NAMES[pr[i]]}')
print(f'{len(hif)} test windows (30 dB) with R_f > 100 ohm: relay missed, CNN correct')
savefig('qualitative_examples.png')

# single high-resistance example (compact version for the report)
if len(hif):
    fig, ax2 = plt.subplots(1, 2, figsize=(9, 3))
    i = hif[len(hif) // 2]; r = test_rows[i]
    show(ax2[0], ax2[1], r, '')
    ax2[1].set_ylabel('I (pu)'); ax2[0].set_xlabel('time in window (ms)')
    ax2[0].set_title('Voltages'); ax2[1].set_title('Currents')
    fig.suptitle(f'True {CLASS_NAMES[r[2]]}, $R_f$ = {RF[r[0]]:.0f} $\\Omega$:  CNN says {CLASS_NAMES[pc[i]]}, '
                 f'relay says {CLASS_NAMES[pr[i]]}', fontsize=11)
    savefig('qualitative_hif.png')
print(f'{len(wrong)} test windows (30 dB) the CNN got wrong')

# most common CNN mistakes
pairs = {}
for t_, p_ in zip(y_test[pc != y_test], pc[pc != y_test]):
    pairs[(CLASS_NAMES[t_], CLASS_NAMES[p_])] = pairs.get((CLASS_NAMES[t_], CLASS_NAMES[p_]), 0) + 1
top = sorted(pairs.items(), key=lambda kv: -kv[1])[:5]
print('Most common CNN mistakes (true -> predicted, count):', top)
results['cnn_top_mistakes_30dB'] = [[a, b_, n] for (a, b_), n in top]

class FaultMLP(nn.Module):
    # 6 x 333 window -> flatten (1998 numbers) -> 256 -> 128 -> 11 class scores
    def __init__(self, n_classes=11):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.Linear(6 * WIN, 256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, n_classes))

    def forward(self, x):
        x = torch.sign(x) * torch.log1p(x.abs())    # same input compression as the CNN
        return self.net(x)

torch.manual_seed(1); np.random.seed(1)
mlp = FaultMLP(N_CLASSES).to(device)
N_PARAMS_MLP = sum(p.numel() for p in mlp.parameters() if p.requires_grad)
print(mlp)
print(f'Trainable parameters: {N_PARAMS_MLP:,}  (CNN: {N_PARAMS:,})')

CKPT_MLP = os.path.join(PROJECT_DIR, 'fault_mlp.pt')
if REUSE_SAVED_MODELS and os.path.exists(CKPT_MLP) and 'mlp' in OLD_RESULTS:
    mlp.load_state_dict(torch.load(CKPT_MLP, map_location=device))
    hist_mlp = OLD_RESULTS['mlp']['history']
    print('Loaded the saved MLP from', CKPT_MLP)
else:
    hist_mlp = train(mlp)
    torch.save(mlp.state_dict(), CKPT_MLP)

MODELS = {'cnn': model, 'mlp': mlp}
NAMES  = {'cnn': '1-D CNN', 'mlp': 'MLP', 'relay': 'relay rules'}
STYLE  = {'cnn': dict(color=C_CNN, marker='o', ls='-'), 'mlp': dict(color=C_MLP, marker='^', ls='-.'),
          'relay': dict(color=C_RELAY, marker='s', ls='--')}

def predict_all(rows, snr_db=None, seed=0, batch=1024):
    # The same noisy windows go to the CNN, the MLP and the relay rules.
    # (Same seeds as section 5, so the CNN and relay predictions are identical to section 5.)
    for m in MODELS.values():
        m.eval()
    gen = torch.Generator().manual_seed(seed)
    out = {k: [] for k in list(MODELS) + ['relay']}
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            xb = get_windows(rows[i:i + batch], snr_db=snr_db, gen=gen)
            for k, m in MODELS.items():
                out[k].append(m(xb.to(device)).argmax(1).cpu().numpy())
            irms, i0 = relay_features(xb.numpy(), RELAY['H'])
            out['relay'].append(relay_predict(irms, i0, RELAY['pickup'], RELAY['ground']))
    return {k: np.concatenate(v) for k, v in out.items()}

results['mlp'] = {'n_params': N_PARAMS_MLP, 'history': hist_mlp, 'test': {}}
P_TEST = {}
print(f"{'noise':>7s} | {'CNN':>6s} {'MLP':>6s} {'relay':>6s}   (test accuracy)")
for snr in TEST_SNRS:
    key = 'clean' if snr is None else f'{snr} dB'
    P_TEST[key] = predict_all(test_rows, snr, seed=100 + (snr or 0))
    results['mlp']['test'][key] = summary(y_test, P_TEST[key]['mlp'])
    print(f"{key:>7s} | " + ' '.join(f"{(P_TEST[key][k] == y_test).mean():6.3f}" for k in ('cnn', 'mlp', 'relay')))
pm = P_TEST['30 dB']['mlp']
results['mlp']['by_rf_30dB'] = {'accuracy': by_bin(pm == y_test), 'detection': by_bin(pm != NONE_ID)}
print('MLP accuracy by R_f (30 dB):', {l: round(float(v), 3) for l, v in zip(labels, results['mlp']['by_rf_30dB']['accuracy'])})

if NEW_FEEDER_FILES:
    Xn, yn, metan, _ = load_runs(NEW_FEEDER_FILES)
    X_t_main = X_t
    X_t = torch.from_numpy(Xn)                       # get_windows reads from X_t
    rows_n = make_windows(np.arange(len(yn)), yn, metan[:, 6].astype(int), Xn.shape[2], seed=4)
    pn = predict_all(rows_n, 30, seed=130)
    results['new_feeder_30dB'] = {k: summary(rows_n[:, 2], pn[k]) for k in pn}
    results['new_feeder_30dB'].update(windows=int(len(rows_n)), runs=int(len(yn)))
    X_t = X_t_main
    for k in pn:
        print(f"New feeder (30 dB) {NAMES[k]:12s}", results['new_feeder_30dB'][k])
else:
    print('No new-feeder files yet - skipped.')

def relay_eval(w, rows, s):
    irms, i0 = relay_features(w, s['H'])
    return summary(rows[:, 2], relay_predict(irms, i0, s['pickup'], s['ground']))

def relay_tune(w, rows):
    best, settings = -1, None
    for H in (42, 83, 167, 333):
        irms, i0 = relay_features(w, H)
        for pickup in np.round(np.linspace(0.4, 5.0, 47), 2):
            for ground in np.geomspace(0.005, 10.0, 45):
                acc = (relay_predict(irms, i0, pickup, ground) == rows[:, 2]).mean()
                if acc > best:
                    best, settings = acc, dict(H=int(H), pickup=float(pickup), ground=float(ground))
    return settings

def gather(rows, seed, snr_db=None, snr_range=None, batch=1024):
    gen = torch.Generator().manual_seed(seed)
    return np.concatenate([get_windows(rows[i:i + batch], snr_db=snr_db, snr_range=snr_range, gen=gen).numpy()
                           for i in range(0, len(rows), batch)])

if NEW_FEEDER_FILES:
    X_t_main = X_t
    X_t = torch.from_numpy(Xn)                                   # get_windows reads from X_t
    w30_n = gather(rows_n, seed=130, snr_db=30)                  # the same noisy windows as section 7
    w_tune_n = gather(rows_n, seed=0, snr_range=TRAIN_SNR)       # training-style noise for tuning
    X_t = X_t_main
    rng_nf = np.random.default_rng(7)                            # half the runs of every class for tuning
    nf_half = np.zeros(len(yn), bool)
    for c in np.unique(yn):
        idx = np.where(yn == c)[0]
        nf_half[rng_nf.choice(idx, len(idx) // 2, replace=False)] = True
    nfA, nfB = nf_half[rows_n[:, 0]], ~nf_half[rows_n[:, 0]]
    RELAY_NF = relay_tune(w_tune_n[nfA], rows_n[nfA])
    results['new_feeder_relay_retuned'] = {
        'settings': RELAY_NF, 'pickup_A': RELAY_NF['pickup'] * I_BASE,
        'retuned_other_half_30dB': relay_eval(w30_n[nfB], rows_n[nfB], RELAY_NF),
        'original_settings_other_half_30dB': relay_eval(w30_n[nfB], rows_n[nfB], RELAY),
        'cnn_other_half_30dB': summary(rows_n[nfB, 2], pn['cnn'][nfB])}   # CNN on the same half, not retrained
    print('Relay re-tuned on half the 30 km runs:', RELAY_NF, f"(pickup {RELAY_NF['pickup'] * I_BASE:.0f} A RMS)")
    print('  other half, 30 dB:', results['new_feeder_relay_retuned']['retuned_other_half_30dB'])
    print('  same half with the 20 km settings:', results['new_feeder_relay_retuned']['original_settings_other_half_30dB'])
    print('  CNN on the same half (not retrained):', results['new_feeder_relay_retuned']['cnn_other_half_30dB'])
else:
    print('No new-feeder files yet - skipped.')

def residual_rms_A(X):
    # RMS of 3I0 = Ia + Ib + Ic over the last cycle of each run, in amps
    return np.sqrt((X[:, 3:, -WIN:].sum(axis=1) ** 2).mean(axis=1)) * I_BASE

if ARC_FILES:
    Xa, ya, metaa, _ = load_runs(ARC_FILES)
    arc_cols = [str(s) for s in np.atleast_1d(sio.loadmat(ARC_FILES[0], squeeze_me=True)['metaNames'])]
    col = {n: i for i, n in enumerate(arc_cols)}
    fidx_a = metaa[:, col['fault_idx']].astype(int)
    vp_frac = metaa[:, col['Vp_V']] / V_BASE              # arc voltage as a fraction of the peak voltage
    I_ARC = residual_rms_A(Xa)
    slg = np.isin(y_run, XG)                               # resistive AG/BG/CG runs in the training data
    I_TRAIN_MIN = residual_rms_A(X_all[slg]).min()
    print(f'{len(ya)} arcing runs. Arc current (3I0 RMS): {I_ARC.min():.1f} to {I_ARC.max():.1f} A, '
          f'median {np.median(I_ARC):.1f} A')
    print(f'Weakest single-phase-to-ground fault in the training data: {I_TRAIN_MIN:.1f} A')

    X_t_main = X_t
    X_t = torch.from_numpy(Xa)
    rows_a = make_windows(np.arange(len(ya)), ya, fidx_a, Xa.shape[2], balance=False, min_post=WIN // 2)
    pa = predict_all(rows_a, 30, seed=140)
    ta = rows_a[:, 2]; fa = ta != NONE_ID
    i_win = I_ARC[rows_a[:, 0]]

    arc_edges = np.array([0, 10, 20, 40, 80, np.inf]); arc_labels = ['<10', '10-20', '20-40', '40-80', '>80']
    ab = np.digitize(i_win, arc_edges) - 1
    def arc_bin(ok):
        return [float(ok[fa & (ab == k)].mean()) if (fa & (ab == k)).any() else float('nan')
                for k in range(len(arc_labels))]
    results['arc_30dB'] = {'runs': int(len(ya)), 'windows': int(len(rows_a)), 'fault_windows': int(fa.sum()),
                           'current_A': [float(I_ARC.min()), float(np.median(I_ARC)), float(I_ARC.max())],
                           'train_min_current_A': float(I_TRAIN_MIN), 'bins_A': arc_labels,
                           'runs_weaker_than_training': int((I_ARC < I_TRAIN_MIN).sum()),
                           'runs_per_bin': [int((np.digitize(I_ARC, arc_edges) - 1 == k).sum()) for k in range(len(arc_labels))]}
    for k, p in pa.items():
        s = summary(ta, p)
        s['fault_type_acc'] = float((p[fa] == ta[fa]).mean())        # detected AND right phase
        s['detection_by_current'] = arc_bin(p != NONE_ID)
        s['type_acc_by_current'] = arc_bin(p == ta)
        weak = i_win < I_TRAIN_MIN                                     # arcs weaker than any training fault
        s['det_weaker_than_training'] = float((p[fa & weak] != NONE_ID).mean()) if (fa & weak).any() else float('nan')
        s['det_within_training'] = float((p[fa & ~weak] != NONE_ID).mean()) if (fa & ~weak).any() else float('nan')
        pred_names, counts = np.unique([CLASS_NAMES[c] for c in p[fa]], return_counts=True)
        order = np.argsort(-counts)[:4]
        s['predicted_as'] = [[str(pred_names[j]), float(counts[j] / fa.sum())] for j in order]
        results['arc_30dB'][k] = s
        print(f"{NAMES[k]:12s} detected {1 - s['missed_fault']:.3f} | right type {s['fault_type_acc']:.3f} | "
              f"false alarms {s['false_alarm']:.3f} | predicted as " + ', '.join(f'{n} {v:.2f}' for n, v in s['predicted_as']))

    # -- examples for the report: a typical arc the CNN catches and the relay misses, and the weakest arc it misses --
    full = fa & (rows_a[:, 1] >= fidx_a[rows_a[:, 0]])                  # windows entirely after inception
    hit  = np.where(full & (pa['cnn'] == ta) & (pa['relay'] == NONE_ID))[0]
    miss = np.where(full & (pa['cnn'] == NONE_ID))[0]
    ARC_HIT  = hit[np.argmin(np.abs(i_win[hit] - np.median(I_ARC)))] if len(hit) else None
    ARC_MISS = miss[np.argmin(i_win[miss])] if len(miss) else None
    X_t = X_t_main
else:
    print('No arc_*.mat files yet - skipped. Run matlab/arc_data_gen.m and put the files in data/.')

# ---- quantitative summary: accuracy vs R_f, unseen data, arcs vs current ----
has_arc = 'arc_30dB' in results
fig, ax = plt.subplots(1, 3 if has_arc else 2, figsize=(13 if has_arc else 9, 3.2))
for k in ('cnn', 'mlp', 'relay'):
    ax[0].plot(np.arange(len(labels)), by_bin(P_TEST['30 dB'][k] == y_test), label=NAMES[k], **STYLE[k])
ax[0].set_xticks(np.arange(len(labels)), labels, rotation=30); ax[0].set_ylim(0, 1.02)
ax[0].set_xlabel('fault resistance $R_f$ ($\\Omega$)'); ax[0].set_title('(a) Fault-type accuracy vs $R_f$ (test, 30 dB)', fontsize=9.5)
ax[0].legend(fontsize=8)
sets = ['Test set\n(20 km)']
vals = {k: [(P_TEST['30 dB'][k] == y_test).mean()] for k in ('cnn', 'mlp', 'relay')}
if 'new_feeder_30dB' in results:
    sets.append('New feeder\n(30 km)')
    for k in vals: vals[k].append(results['new_feeder_30dB'][k]['accuracy'])
if has_arc:
    sets.append('Arcing HIFs\n(detected)')
    for k in vals: vals[k].append(1 - results['arc_30dB'][k]['missed_fault'])
xs = np.arange(len(sets))
for j, k in enumerate(('cnn', 'mlp', 'relay')):
    ax[1].bar(xs + (j - 1) * 0.27, vals[k], 0.27, color=STYLE[k]['color'], label=NAMES[k])
ax[1].set_xticks(xs, sets); ax[1].set_ylim(0, 1.05); ax[1].grid(axis='x', visible=False)
ax[1].set_title('(b) Accuracy / detection rate, 30 dB', fontsize=9.5)
if has_arc:
    xb = np.arange(len(arc_labels))
    for k in ('cnn', 'mlp', 'relay'):
        ax[2].plot(xb, results['arc_30dB'][k]['detection_by_current'], label=NAMES[k], **STYLE[k])
    ax[2].set_xticks(xb, arc_labels); ax[2].set_ylim(0, 1.02)
    ax[2].set_xlabel('arc current, $3I_0$ RMS (A)')
    ax[2].set_title(f'(c) Arcing faults detected (weakest training fault {I_TRAIN_MIN:.0f} A)', fontsize=9.5)
savefig('final_comparison.png')

# ---- qualitative: resistive HIF the relay misses, a typical arc, the weakest arc the CNN misses ----
def plot_currents(a, X_src, row, fidx, title):
    global X_t
    keep, X_t = X_t, X_src
    w = get_windows(row[None], snr_db=30, gen=torch.Generator().manual_seed(7))[0].numpy()
    X_t = keep
    t_ms = np.arange(WIN) / 20.0
    a.plot(t_ms, w[3:].T * I_BASE, lw=0.9)
    a.plot(t_ms, w[3:].sum(axis=0) * I_BASE, 'k', lw=1.2)
    if 0 <= fidx - row[1] < WIN:
        a.axvline((fidx - row[1]) / 20.0, color='k', ls='--', lw=0.8)
    a.set_xlabel('time in window (ms)'); a.set_title(title, fontsize=8.5)

panels = []
if len(hif):
    i = hif[len(hif) // 2]; r = test_rows[i]
    panels.append((X_t, r, FAULT_IDX[r[0]],
                   f"(a) Resistive {CLASS_NAMES[r[2]]}, $R_f$ = {RF[r[0]]:.0f} $\\Omega$\n"
                   f"CNN {CLASS_NAMES[P_TEST['30 dB']['cnn'][i]]}, MLP {CLASS_NAMES[P_TEST['30 dB']['mlp'][i]]}, "
                   f"relay {CLASS_NAMES[P_TEST['30 dB']['relay'][i]]}"))
if has_arc:
    Xa_t = torch.from_numpy(Xa)
    for tag, i in (('(b) Typical arc', ARC_HIT), ('(c) Weakest arc the CNN misses', ARC_MISS)):
        if i is not None:
            r = rows_a[i]
            panels.append((Xa_t, r, fidx_a[r[0]],
                           f"{tag}: {CLASS_NAMES[r[2]]}, {I_ARC[r[0]]:.0f} A\n"
                           f"CNN {CLASS_NAMES[pa['cnn'][i]]}, MLP {CLASS_NAMES[pa['mlp'][i]]}, relay {CLASS_NAMES[pa['relay'][i]]}"))
if panels:
    fig, ax = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.1), squeeze=False)
    for a, (X_src, r, fidx, title) in zip(ax[0], panels):
        plot_currents(a, X_src, r, fidx, title)
    ax[0, 0].set_ylabel('current (A)')
    ax[0, 0].legend(['$I_a$', '$I_b$', '$I_c$', '$3I_0$'], fontsize=7, ncol=4, loc='lower left')
    savefig('qualitative_final.png')

with open(RESULTS_PATH, 'w') as f:
    json.dump(results, f, indent=2, default=float)
print('Saved results.json and figures to', PROJECT_DIR)
