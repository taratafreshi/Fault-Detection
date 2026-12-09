"""Turns results.json into LaTeX macros (report/results_numbers.tex) so the report never has hand-copied numbers.

Usage: python python/make_report_numbers.py results.json report/results_numbers.tex
"""
import json
import sys

r = json.load(open(sys.argv[1]))
out = []
def m(name, value):
    out.append(f'\\newcommand{{\\{name}}}{{{value}}}')
def pct(x):
    return '$<$0.1' if 0 < x < 0.0005 else f'{100 * x:.1f}'

w = r['windows']
fault_classes = [k for k in w if k != 'NONE']
m('NRuns', f"{sum(r['runs_per_split']):,}")
m('NRunsTrain', f"{r['runs_per_split'][0]:,}"); m('NRunsVal', f"{r['runs_per_split'][1]:,}"); m('NRunsTest', f"{r['runs_per_split'][2]:,}")
for i, name in enumerate(('Train', 'Val', 'Test')):
    m(f'NWin{name}', f"{sum(v[i] for v in w.values()):,}")
    m(f'NWinClass{name}', f"{round(sum(w[k][i] for k in fault_classes) / len(fault_classes)):,}")
m('NParams', f"{r['n_params']:,}")
rs = r['relay_settings']
m('RelayH', rs['H']); m('RelayHms', f"{rs['H'] / 20:.1f}")
m('RelayPickup', f"{rs['pickup']:.2f}"); m('RelayGround', f"{rs['ground']:.3f}")
m('RelayTrainAcc', pct(r['relay_train_acc']))
va = r['history']['val_acc']
best = max(range(len(va)), key=lambda i: va[i])
m('BestVal', pct(va[best])); m('BestEpoch', best + 1); m('Epochs', r['epochs'])
for key, tag in (('clean', 'Clean'), ('40 dB', 'Forty'), ('30 dB', 'Thirty'), ('20 dB', 'Twenty')):
    t = r['test'][key]
    for model, mtag in (('cnn', 'Cnn'), ('relay', 'Relay')):
        m(f'{mtag}Acc{tag}', pct(t[model]['accuracy']))
        m(f'{mtag}Miss{tag}', pct(t[model]['missed_fault']))
        m(f'{mtag}FA{tag}', pct(t[model]['false_alarm']))
b = r['by_rf_30dB']
for k, tag in ((0, 'RfA'), (1, 'RfB'), (2, 'RfC'), (3, 'RfD'), (4, 'RfE'), (5, 'RfF')):
    for model, mtag in (('cnn', 'Cnn'), ('relay', 'Relay')):
        acc, det = b['accuracy'][model][k], b['detection'][model][k]
        m(f'{mtag}Acc{tag}', '--' if acc != acc else pct(acc))
        m(f'{mtag}Det{tag}', '--' if det != det else pct(det))
if 'new_feeder_30dB' in r:
    nf = r['new_feeder_30dB']
    m('NFRuns', nf['runs'])
    for model, mtag in (('cnn', 'Cnn'), ('relay', 'Relay')):
        m(f'NF{mtag}Acc', pct(nf[model]['accuracy'])); m(f'NF{mtag}Miss', pct(nf[model]['missed_fault']))
    m('NFTableRow', '\\midrule New feeder, 30 dB & ' + pct(nf['cnn']['accuracy']) + ' & ' + pct(nf['cnn']['missed_fault'])
      + ' & ' + pct(nf['cnn']['false_alarm']) + ' & ' + pct(nf['relay']['accuracy']) + ' & '
      + pct(nf['relay']['missed_fault']) + ' & ' + pct(nf['relay']['false_alarm']) + ' \\\\')
    m('HasNewFeeder', '1')
else:
    m('NFTableRow', '')
    m('HasNewFeeder', '0')
top = r.get('cnn_top_mistakes_30dB', [])
m('TopMistakes', ', '.join(f'{a}$\\rightarrow${b_} ({n})' for a, b_, n in top[:3]) or 'none')
n_test_win = sum(v[2] for v in r['windows'].values())
m('NWrongCnn', round((1 - r['test']['30 dB']['cnn']['accuracy']) * n_test_win))   # all CNN test mistakes at 30 dB

# ---- MLP comparison model ----
if 'mlp' in r:
    mp = r['mlp']
    m('HasMlp', '1'); m('MlpParams', f"{mp['n_params']:,}")
    for key, tag in (('clean', 'Clean'), ('40 dB', 'Forty'), ('30 dB', 'Thirty'), ('20 dB', 'Twenty')):
        m(f'MlpAcc{tag}', pct(mp['test'][key]['accuracy']))
        m(f'MlpMiss{tag}', pct(mp['test'][key]['missed_fault']))
        m(f'MlpFA{tag}', pct(mp['test'][key]['false_alarm']))
    for k, tag in enumerate(('RfA', 'RfB', 'RfC', 'RfD', 'RfE', 'RfF')):
        acc, det = mp['by_rf_30dB']['accuracy'][k], mp['by_rf_30dB']['detection'][k]
        m(f'MlpAcc{tag}', '--' if acc != acc else pct(acc))
        m(f'MlpDet{tag}', '--' if det != det else pct(det))
    va = mp['history']['val_acc']
    m('MlpBestVal', pct(max(va)))
    if 'new_feeder_30dB' in r and 'mlp' in r['new_feeder_30dB']:
        m('NFMlpAcc', pct(r['new_feeder_30dB']['mlp']['accuracy'])); m('NFMlpMiss', pct(r['new_feeder_30dB']['mlp']['missed_fault']))
else:
    m('HasMlp', '0')

# ---- arcing high-impedance faults ----
if 'arc_30dB' in r:
    a = r['arc_30dB']
    m('HasArc', '1')
    m('ArcRuns', a['runs']); m('ArcWin', f"{a['windows']:,}"); m('ArcFaultWin', f"{a['fault_windows']:,}")
    m('ArcIMin', f"{a['current_A'][0]:.0f}"); m('ArcIMed', f"{a['current_A'][1]:.0f}"); m('ArcIMax', f"{a['current_A'][2]:.0f}")
    m('ArcTrainMin', f"{a['train_min_current_A']:.0f}")
    m('ArcRunsWeak', a.get('runs_weaker_than_training', 0))
    for model, mtag in (('cnn', 'Cnn'), ('mlp', 'Mlp'), ('relay', 'Relay')):
        if model not in a:
            continue
        s = a[model]
        m(f'Arc{mtag}Det', pct(1 - s['missed_fault'])); m(f'Arc{mtag}Type', pct(s['fault_type_acc']))
        m(f'Arc{mtag}FA', pct(s['false_alarm']))
        for key, tag in (('det_within_training', 'DetStrong'), ('det_weaker_than_training', 'DetWeak')):
            v = s.get(key, float('nan'))
            m(f'Arc{mtag}{tag}', '--' if v != v else pct(v))
        for k, tag in enumerate('ABCDE'):
            d = s['detection_by_current'][k]
            m(f'Arc{mtag}DetBin{tag}', '--' if d != d else pct(d))
        m(f'Arc{mtag}PredAs', ', '.join(f'{n} {pct(v)}\\%' for n, v in s['predicted_as']))
else:
    m('HasArc', '0')
open(sys.argv[2], 'w').write('% generated by python/make_report_numbers.py - do not edit by hand\n' + '\n'.join(out) + '\n')
print('wrote', sys.argv[2], len(out), 'macros')
