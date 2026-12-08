import json
import numpy as np
from surgrefine.predictions import segments

PHASES = ['Preparation', 'Calot triangle dissection', 'Clipping and cutting', 'Gallbladder dissection', 'Gallbladder packaging', 'Cleaning/coagulation', 'Gallbladder retraction']

def inputs(y, p, mode):
    r = []
    for c, a, b in segments(y):
        c, a, b = map(int, (c, a, b))
        d = dict(phase=c, seconds=b - a)
        if mode == 'scores':
            scores = p[a:b].mean(0)
            alt = max((j for j in range(7) if j != c), key=lambda j: float(scores[j]))
            d.update(score_pct=round(100 * float(scores[c]), 1), alternative_phase=alt, alternative_score_pct=round(100 * float(scores[alt]), 1))
        r.append(d)
    assert sum((d['seconds'] for d in r)) == len(y)
    ref = np.repeat([d['phase'] for d in r], [d['seconds'] for d in r])
    assert np.array_equal(ref, y)
    return r

def prompt(y, p, mode):
    basics = f'Correct this predicted surgical phase sequence. Keep a segment unless the evidence supports a change. You may relabel, merge or split segments. Phases can recur or be skipped. Return the full timeline, from the start, as JSON with a segments list. Each segment has phase (integer ID) and seconds (positive integer duration). The durations must add up to exactly {len(y)} seconds, with no gaps or overlaps. Phase IDs 0–6 in order: ' + json.dumps(PHASES) + '.\n'
    if mode == 'scores':
        basics += 'The scores are percentages averaged over each original segment. The alternative is its highest-scoring other phase. Do not return scores.\n'
    return basics + 'Predicted timeline: ' + json.dumps(inputs(y, p, mode), separators=(',', ':'))

def unique(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError('duplicate JSON key')
        d[k] = v
    return d

def output(raw, n):
    r = json.loads(raw, object_pairs_hook=unique)
    if type(r) != dict or set(r) != {'segments'} or type(r['segments']) != list or (not r['segments']):
        raise ValueError('schema')
    phase = []
    duration = []
    for s in r['segments']:
        if type(s) != dict or set(s) != {'phase', 'seconds'} or type(s['phase']) != int or (type(s['seconds']) != int) or (not 0 <= s['phase'] < 7) or (not 1 <= s['seconds'] <= n):
            raise ValueError('invalid segment')
        phase.append(s['phase'])
        duration.append(s['seconds'])
    if sum(duration) != n:
        raise ValueError('wrong timeline length')
    return np.repeat(phase, duration).astype(np.int64, copy=False)
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['segments'], 'properties': {'segments': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['phase', 'seconds'], 'properties': {'phase': {'type': 'integer'}, 'seconds': {'type': 'integer'}}}}}}
