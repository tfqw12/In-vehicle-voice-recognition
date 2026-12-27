"""Check public paired counts and enumerate the small speaker-pair bootstrap."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2] / 'results/public/target_speaker_v1/stage7'
REVS = BASE / 'revision'
REGS = ('same_session','wrong_speaker')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def pair_totals(table, split):
    result = []
    for pair in sorted({r['pair'] for r in table if r['split']==split}):
        rr = [r for r in table if r['pair']==pair]
        values = []
        for reg in REGS:
            sub = [r for r in rr if r['registration']==reg]
            values.append([sum(int(r[k]) for r in sub) for k in ('chars','error_change')])
        assert values[0][0] == values[1][0] > 0
        result.append([values[0][0],values[0][1],values[1][1]])
    return np.array(result)


def calculate(a,b):
    rate = lambda x: 100*x[...,1:]/x[...,:1]
    e1, e2, pooled = rate(a),rate(b),rate(a+b)
    gap = e2-e1
    return np.concatenate([e1,e2,pooled,gap,(gap[...,1:]-gap[...,:1])],axis=-1)


def enumerate_pairs(table):
    a,b = [pair_totals(table,s) for s in ('Eval1','Eval2')]
    assert a.shape == b.shape == (3,3)
    ix = np.array(list(product(range(3),repeat=6)))
    draws = calculate(a[ix[:,:3]].sum(axis=1), b[ix[:,3:]].sum(axis=1))
    point = calculate(a.sum(axis=0), b.sum(axis=0))
    names = [s+'_'+reg for s in ('Eval1','Eval2','pooled','Eval2_minus_Eval1')
             for reg in ('same','wrong')] + ['set_by_registration']
    return [dict(contrast=name,effect_pp=p,low_pp=l,high_pp=h,ordered_draws=len(draws))
            for name,p,(l,h) in zip(names,point,np.quantile(draws,[.025,.975],axis=0).T)]


def verify():
    sessions = read(REVS/'sessions.csv')
    archived = [r for r in read(BASE/'external_core_session_differences.csv') if r['kind']=='conversation']
    assert len(sessions)==len(archived)==50
    for r in sessions:
        match, = [s for s in archived if (s['anonymous_session'],s['registration'])==(r['session'],r['registration'])]
        assert int(r['chars'])==int(match['reference_units'])
        assert int(r['error_change'])==int(match['raw_all_03_errors'])-int(match['hard_025_errors'])
    for row in read(BASE/'enrollment_challenge_summary.csv'):
        if row['kind']=='conversation':
            e = sum(int(row[k]) for k in ('substitutions','deletions','insertions'))
            assert abs(e/int(row['reference_units'])-float(row['cer'])) < 1e-10
    for r in read(REVS/'absent_pairs.csv'):
        assert sum(int(r[k]) for k in ('neither','fallback_only','gate_only','both'))==int(r['controls'])
    results = enumerate_pairs(sessions)
    assert np.allclose([r['effect_pp'] for r in results[-3:]],
                       [float(r['effect_pp']) for r in read(REVS/'interactions.csv')])
    return results


if __name__=='__main__':
    results = verify()
    with (REVS/'pair_sensitivity.csv').open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print('Verified all 50 session contrasts and 729 paired cluster draws.')
