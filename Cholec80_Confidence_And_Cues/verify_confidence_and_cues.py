"""Recompute the held-out confidence and tool/anatomy tables from archived replies."""
import argparse
import ast
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'whole_timeline_raw_panel'), str(ROOT / 'reference_code')]
from runner import output, prompt
from surgrefine.metrics import _phase_prj, f1_at_k

VIDEOS = [f'video{i}' for i in range(49, 81)]
BACKS = {'SurgicalMamba': ('mamba', 'results-414951'), 'TCN': ('tcn', 'tcn_gpt/tcn-input')}
METHODS = {'Raw backbone': 'raw', 'LLM: labels + confidence': 'scores',
           'LLM: labels + confidence + tools + anatomy': 'objects'}
MODEL_NAMES = {'No LLM': 'control', 'GPT-6.2 Sol': 'openai', 'Claude Sonnet 5.5': 'claude',
               'Gemini 3.1 Pro Preview': 'gemini'}
METRICS = ('Accuracy (%)', 'Jaccard (%)', 'Precision (%)', 'Recall (%)', 'F1@50 (%) - diagnostic only')


def read_jsonl(p):
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    idx = {r['video']: r for r in rows}
    assert len(rows) == len(idx) == 32 and set(idx) == set(VIDEOS), p
    return idx


def take(path, names, ns):
    # Import only the named functions from the included historical source;
    # the original launcher's top-level job and network code is not run.
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cue_suffix(video, n, yolo, anatomy, fn):
    with np.load(yolo / f'{video}.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(a['seconds'], np.arange(n))
        names = a['tools'].tolist()
        bits = (a['confidence'] > 0).astype(np.int64) @ (1 << np.arange(len(names)))
        tool_text = fn['suffix_tool'](bits, names)
    with np.load(anatomy / f'{video}-anatomy.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(a['seconds'], np.arange(n))
        return tool_text + fn['suffix_anatomy'](a['pixel_fractions'], a['classes'].tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write-csv', type=Path)
    p.add_argument('--yolo', type=Path, default=ROOT/'object_cues_full/yolo')
    p.add_argument('--anatomy', type=Path, default=ROOT/'object_cues_full/anatomy')
    a = p.parse_args()
    cue = take(ROOT/'object_cues_full/run_full.py', {'suffix_tool', 'suffix_anatomy'}, dict(np=np,json=json))
    claude = take(ROOT/'whole_timeline_simple/whole.py', {'unique', 'output'}, dict(np=np,json=json))['output']
    with (ROOT/'Cholec80_Confidence_And_Cues_Results.csv').open() as f:
        rd = csv.DictReader(f)
        fields, table = rd.fieldnames, list(rd)
    with (ROOT/'raw_outputs/source_manifest.csv').open() as f:
        audit = {(r['backbone'],r['model'],r['method']): r for r in csv.DictReader(f)}
    llms = {r['model'] for r in csv.DictReader((ROOT/'model_revisions.tsv').open(),delimiter='\t')} | {'openai','claude','gemini'}
    assert len(llms)==19 and len(audit)==76 and len(table)==78
    fixed = {}
    for bb, folder in BACKS.values():
        plans = {m: read_jsonl(ROOT/'exact_prompts'/f'{bb}-{m}.jsonl') for m in ('scores','objects')}
        assert sum(q['seconds'] for q in plans['scores'].values()) == 76757
        for v in VIDEOS:
            s = plans['scores'][v]
            n = s['seconds']
            with np.load(ROOT/folder/f'{v}.npz', allow_pickle=False) as f:
                raw, pr = f['phase_pred'][:n], f['phase_probs'][:n]
            gt = np.loadtxt(ROOT/'reference/labels'/f'{v}.csv',delimiter=',',dtype=int,skiprows=1,ndmin=2)[:n]
            np.testing.assert_array_equal(gt[:,0], np.arange(n))
            assert pr.shape==(n,7) and np.array_equal(pr.argmax(axis=1),raw)
            text = prompt(raw, pr, 'scores')
            extra = plans['objects'][v]
            assert text == s['prompt'] and sha(text) == s['sha256'], (bb,v,'scores')
            augmented = text + cue_suffix(v,n,a.yolo,a.anatomy,cue)
            assert extra['seconds']==n and augmented==extra['prompt'] and sha(augmented)==extra['sha256'], (bb,v,'objects')
            fixed[bb,v] = (raw,gt[:,1],n,{m:plans[m][v]['sha256'] for m in plans})
    checked, seen, counts = [], set(), {'scores':[0,0],'objects':[0,0]}
    for r in table:
        bb = BACKS[r['Backbone']][0]
        model, method = MODEL_NAMES.get(r['LLM'],r['LLM']), METHODS[r['Method']]
        key = bb,model,method
        assert key not in seen
        seen.add(key)
        rr = {} if method=='raw' else read_jsonl(ROOT/'raw_outputs'/model/f'{bb}-{method}.jsonl')
        scores, usable, nonempty = [],0,0
        parser = claude if model=='claude' and method=='scores' else output
        for v in VIDEOS:
            raw,g,n,hashes = fixed[bb,v]
            z = raw
            if rr:
                q = rr[v]
                assert q['sha256']==hashes[method], (key,v)
                try:
                    z, ok = parser(q['response'],n), True
                except (ValueError,TypeError,KeyError):
                    ok = False
                if 'valid' in q:
                    assert q['valid']==ok, (key,v)
                usable += ok
                nonempty += bool(q['response'])
            pr,rec,j,_ = _phase_prj(g,z)
            scores.append([100*(g==z).mean(),100*j,100*pr,100*rec,f1_at_k(g,z,.50)])
        vals = np.mean(scores,axis=0)
        row=dict(r)
        for k,value in zip(METRICS,vals,strict=True):
            if r[k]:
                assert abs(float(r[k])-value)<0.000000501, (key,k,r[k],value)
                row[k]=f'{value:.6f}'
        if rr:
            assert usable==int(r['Usable LLM replies'])==int(audit[key]['usable_replies']), key
            assert nonempty==int(audit[key]['nonempty_replies']), key
            counts[method][0]+=len(rr)
            counts[method][1]+=usable
        checked.append(row)
    assert seen==set(audit)|{(b,'control','raw') for b in ('mamba','tcn')}
    assert all(n==1216 for n,_ in counts.values())
    if a.write_csv:
        with a.write_csv.open('x',newline='') as f:
            w=csv.DictWriter(f,fields); w.writeheader(); w.writerows(checked)
    print(f'PASS: {len(checked)} result rows, 128 exact prompts and {sum(n for n,_ in counts.values())} archived replies verified.')
    for method,(n,valid) in counts.items():
        print(f'{method}: {valid}/{n} usable; invalid replies were scored as raw predictions.')

if __name__=='__main__':
    main()
