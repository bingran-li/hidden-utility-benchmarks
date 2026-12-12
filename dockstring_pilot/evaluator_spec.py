"""Diagnostic pilot: JAK2 selective-probe score panel, not validated probe efficacy.
Directions motivated by chemical probe selectivity; all numerical U parameters are
modeling assumptions fixed before score inspection; not validated activity thresholds.
Calibration is relative median/IQR per target; no baseline-dependent tuning.
"""
import csv
import numpy as np
NAME = 'DOCKSTRING probe9 (diagnostic pilot)'
ATTRS = ['JAK2','IGF1R','KIT','LCK','MAPK14','MAPKAPK2','MET','PTK2','SRC']
LABELS = [f'{n} docking score (kcal/mol)' for n in ATTRS]
DIRECTIONS = ['min'] + ['max'] * 8
PANEL_A = (0,3)
LEVELS = [0.3,0.5,0.7]
SLICE = {}
SLICE_NOTE = 'other 7 scores at their medians; not actual projected-point U'
CALIBRATION = None
LOAD_INFO = None


def load(path):
    global CALIBRATION, SLICE, LOAD_INFO
    rows=[]; excluded=0; source_ids=[]
    with open(path, newline='') as f:
        reader=csv.DictReader(f, delimiter='\t')
        if not set(ATTRS) <= set(reader.fieldnames or []):
            raise ValueError('missing required target columns')
        for i,row in enumerate(reader):
            try: vals=[float(row[n]) for n in ATTRS]
            except (ValueError,TypeError): excluded+=1;continue
            if not np.isfinite(vals).all(): excluded+=1;continue
            rows.append(vals);source_ids.append(i)
    Y=np.array(rows)
    med=np.median(Y,axis=0);q=np.quantile(Y,[.25,.75],axis=0);b=(q[1]-q[0])/2
    if np.any(b<=0): raise ValueError('zero calibration IQR')
    CALIBRATION={'median':med.tolist(),'scale_half_iqr':b.tolist(),'alpha':.5,
                 'status':'relative-screening modeling assumptions, not activity thresholds'}
    SLICE={j:float(med[j]) for j in range(9) if j not in PANEL_A}
    LOAD_INFO={'total_rows':len(rows)+excluded,'excluded_nonfinite':excluded,
               'source_row_ids':source_ids}
    return Y


def utility_alpha(Y,alpha=.5):
    if CALIBRATION is None:raise RuntimeError('call load before utility')
    med=np.array(CALIBRATION['median']);b=np.array(CALIBRATION['scale_half_iqr'])
    x=(np.asarray(Y)-med)/b;x[:,0]*=-1
    logd=-np.logaddexp(0,-x)
    return np.exp(alpha*logd[:,0]+(1-alpha)*logd[:,1:].mean(axis=1))


def utility(Y):return utility_alpha(Y,.5)
