"""Evaluator-side driver; separate diagnostic pilot, no changes to original results."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from bench.instance import load_instance
from bench.protocol import STANDARD_CONFIGS
from bench.runner import run_episode
from verifier.verify import verify
from d_cpu.ablate_method import DiagnosticEIUU


class RecommendationReplay(DiagnosticEIUU):
    def __init__(self, seed, search, schedule, actions):
        super().__init__(seed, search, True, schedule)
        self.actions = iter(actions)

    def act(self, feedback):
        self._ingest(feedback)
        action = next(self.actions)
        return self._recommend_action() if action['type'] == 'recommend' else action


def schedule_from_log(path):
    n = 0; schedule = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r['kind'] != 'step':
            continue
        if r['action']['type'] == 'evaluate':
            n += 1
        elif r['action']['type'] == 'utility':
            schedule.append(n)
    return schedule


def run_seed(inst, seed, schedule, out, data, context):
    for search in (0, 1):
        prior_path = out / f's{seed}-S{search}R0.jsonl'
        for rec in (0, 1):
            path = out / f's{seed}-S{search}R{rec}.jsonl'
            if path.exists():
                report = verify(str(path), str(data), str(context) if context is not None else None, True)
                if report['ok']:
                    continue
                path.rename(out / (path.name + '.interrupted-' + str(time.time_ns())))
            if rec:
                actions = [json.loads(l)['action'] for l in prior_path.read_text().splitlines()
                           if json.loads(l)['kind'] == 'step']
                algo = RecommendationReplay(seed, search, schedule, actions)
            else:
                algo = DiagnosticEIUU(seed, search, False, schedule)
            end = run_episode(inst, STANDARD_CONFIGS['alternating'], algo, log_path=path,
                              algorithm_meta={'label': 'pilot', 'diagnostic_only': True,
                                              'seed': seed, 'search_posterior': bool(search),
                                              'recommend_posterior': bool(rec),
                                              'query_schedule': schedule, 'rng_index': 'property evaluation count'})
            report = verify(str(path), str(data), str(context) if context is not None else None, True)
            if not report['ok'] or end['status'] != 'completed':
                raise RuntimeError((path.name, report, end.get('reason')))
            print(json.dumps({'file': path.name, 'verified': True, 'regret': report['recomputed_scores']['regret']}), flush=True)


def summarize(out, data, context):
    reports = []; rows = []; ends = {}
    for seed in range(20):
        for s in (0, 1):
            for r in (0, 1):
                path = out / f's{seed}-S{s}R{r}.jsonl'
                records = [json.loads(l) for l in path.read_text().splitlines()]
                rep = verify(str(path), str(data), str(context) if context is not None else None, True)
                assert rep['ok'], rep
                reports.append({'log': str(path), **rep})
                e = records[-1]; ends[seed, s, r] = e
                sc = rep['recomputed_scores']
                rows.append({'seed': seed, 'search': s, 'recommend': r, 'regret': sc['regret'],
                             'search_loss': sc['search_loss'], 'select_loss': sc['select_loss'],
                             'failed': sc['failed'], 'status': e['status'],
                             'evals': e['counts']['property_evaluations'], 'utils': e['counts']['utility_observations'],
                             'rejected': e['counts']['rejected']})
    for seed in range(20):
        for s in (0, 1):
            a, b = ends[seed, s, 0], ends[seed, s, 1]
            assert a['evaluated'] == b['evaluated'] and a['utility_observed'] == b['utility_observed']
    means = {f'S{s}R{r}': {k: float(np.mean([x[k] for x in rows if x['search'] == s and x['recommend'] == r]))
                           for k in ['regret', 'search_loss', 'select_loss']}
             for s in (0, 1) for r in (0, 1)}
    def vec(s, r):
        return np.array([ends[i, s, r]['scores']['regret'] for i in range(20)])
    rng = np.random.default_rng(20261207)
    comparisons = {}
    for name, d in [('search_effect_R0', vec(1,0)-vec(0,0)), ('search_effect_R1', vec(1,1)-vec(0,1)),
                    ('recommend_effect_S0', vec(0,1)-vec(0,0)), ('recommend_effect_S1', vec(1,1)-vec(1,0)),
                    ('both_vs_neither', vec(1,1)-vec(0,0)),
                    ('interaction', vec(1,1)-vec(1,0)-vec(0,1)+vec(0,0))]:
        boot = d[rng.integers(0,20,size=(10000,20))].mean(axis=1)
        comparisons[name] = {'mean_diff': float(d.mean()), 'ci95': np.percentile(boot,[2.5,97.5]).tolist()}
    summary = {'label': 'pilot', 'diagnostic_only': True, 'verified': len(reports),
               'failed': sum(x['failed'] for x in rows), 'means': means, 'comparisons': comparisons,
               'rng': 'evaluation-indexed common random numbers',
               'schedule': 'per-seed original ON query times fixed; query objects adaptive KG',
               'caution': 'S changes evaluation trajectory and therefore future query objects/posterior; not a pure direct search effect. Not original algorithm ranking.'}
    for name, obj in [('summary.json',summary), ('verify.json',reports)]:
        with (out/name).open('x') as f: json.dump(obj,f,indent=2)
    with (out/'replicates.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,type=Path); p.add_argument('--context',required=True,type=Path)
    p.add_argument('--original-root',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',type=int);p.add_argument('--summarize',action='store_true')
    p.add_argument('--synthetic',action='store_true')
    a=p.parse_args(); a.out.mkdir(exist_ok=True)
    if a.summarize: summarize(a.out,a.data,a.context)
    else:
        inst=load_instance(str(a.data),str(a.context),None,None,not a.synthetic)
        schedule = [8,8,15,20,30,40] if a.synthetic else schedule_from_log(
            a.original_root/f'full-s{a.seed//2*2}'/'on-eiuu'/f'eiuu-alternating-s{a.seed}.jsonl')
        run_seed(inst,a.seed,schedule,a.out,a.data,a.context)
