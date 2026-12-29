"""Recalculate the chapter's measurements from each available lab trace."""
import argparse
from collections import Counter
from pathlib import Path
import json
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('evidence', type=Path)
args = parser.parse_args()


def verify_replicas(files):
    out = []
    for path in files:
        d = json.loads(path.read_text())
        row = {}
        for policy in ('roundrobin', 'affinity'):
            r = d[policy]
            hits = sum(t['after']['hits'] - t['before']['hits'] for t in r['rows'])
            queries = sum(t['after']['queries'] - t['before']['queries'] for t in r['rows'])
            assert hits == r['hits'] and queries == r['queried'] == 170
            assert len(set(t['id'] for t in r['rows'])) == 10
            assert all(t['http'] == 200 and t['echo_matches'] for t in r['rows'])
            row[policy] = dict(hits=hits, queries=queries,
                               placement=''.join(t['pod_header'] for t in r['rows']))
        for case in ('blind', 'load'):
            assert d[case]['load']['A']['running'] == d[case]['load']['A']['waiting'] == 1
            assert d[case]['load']['B']['running'] == d[case]['load']['B']['waiting'] == 0
            row[case] = d[case]['probe_elapsed_ms']
        assert [x['hits'] for x in d['recovery']['prefix']] == [0, 16, 8, 16, 0, 0]
        assert [x['hits'] for x in d['recovery']['replacement']] == [0, 16]
        out.append(row)
    assert out, 'Missing replicas*.json evidence'
    return {'trials': out, 'median_probe_elapsed_ms':
            {k: statistics.median(r[k] for r in out) for k in ('blind', 'load')}}


def verify_kind(path):
    d = json.loads(path.read_text())
    assert d['cleaned_up'] and d['node']['architecture'] == 'arm64'
    assert d['broken']['ready_endpoints'] == [] and d['broken']['unchanged_pods']
    assert d['broken']['request']['status'] == 0 and d['repaired']['status'] == 200
    assert len(set(d['one_tunnel'])) == 1 and len(d['one_tunnel']) == 3
    assert len(d['pool']) == len(d['replaced']) == len(d['rolled']) == 2
    def uids(label):
        return {p['uid'] for p in d[label]}
    assert len(uids('pool') & uids('replaced')) == 1
    assert not (uids('replaced') & uids('rolled'))
    a = d['solo'][0]['pod']
    labels = {p['name']: ('A' if p['name'] == a else 'B') for p in d['pool']}
    row = {'file': path.name, 'during_replacement': 'pass' if isinstance(d['during'],list) else 'failure'}
    for label in ('solo','pair','healed','afterrollout'):
        assert all(r['status']==200 and r['echo'] for r in d[label])
    for burst in ('pair', 'settled'):
        if burst not in d:
            continue
        assert len(set(r['id'] for r in d[burst])) == 10
        assert all(r['status']==200 and r['echo'] for r in d[burst])
        destinations = ''.join(labels[r['pod']] for r in d[burst])
        counts = Counter(destinations)
        row[burst] = dict(destinations=destinations, counts=dict(counts))
        if burst == 'settled':
            after = d['metrics_after_settled']
            before = d['metrics_after_pair']
            hits = 0
            for pod in labels:
                def delta(key):
                    name = 'vllm:prefix_cache_' + key
                    return int(after[pod].get(name,0) - before[pod].get(name,0))
                assert delta('queries') == 17 * counts[labels[pod]]
                hits += delta('hits')
            row[burst].update(hits=hits, queries=170)
    return row


if __name__ == '__main__':
    root = args.evidence
    summary = {'simulator':verify_replicas(sorted(root.glob('replicas*.json'))),
               'kind':[verify_kind(p) for p in sorted(root.glob('kind*.json'))]}
    if (root/'scores.json').is_file():
        scores = json.loads((root/'scores.json').read_text())
        assert [[e['QueueScore'] for e in r] for r in scores] == [[0,1],[1,1],[1,None]]
        assert [[e['PrefixScore'] for e in r] for r in scores] == [[1,0],[.5,0],[0,1]]
        summary['upstream_scorers_checked'] = True
    if (root/'scored-route.json').is_file():
        report = json.loads((root/'scored-route.json').read_text())
        observed = {'queue': [], 'prefix': []}
        for trial in report['trials']:
            w = trial['weights']
            scores = {s['Replica']: w['queue']*s['QueueScore'] + w['prefix']*s['PrefixScore']
                      for s in trial['plugin_scores']}
            assert scores == trial['lab_scores']
            assert trial['warm_hit_deltas'] == [0,16]
            assert trial['A_before_dispatch']['waiting'] == trial['A_before_dispatch']['running'] == 1
            assert trial['load_at_scoring']['B']['waiting'] == 0
            answer = trial['response']
            assert answer['http'] == 200 and answer['echo_matches']
            assert trial['selected'] == max(scores,key=scores.get) == answer['pod_header']
            assert answer['id'] == trial['condition']
            key = 'queue' if w['queue'] > w['prefix'] else 'prefix'
            observed[key].append(trial['dispatch_through_echo_ms'])
        assert len(observed['queue']) == len(observed['prefix']) == 3
        medians = {k: statistics.median(v) for k,v in observed.items()}
        assert medians == report['median_dispatch_through_echo_ms']
        summary['scored_route_median_dispatch_through_echo_ms'] = medians
    for report in ('live-epp', 'live-prefix', 'live-membership'):
        if (root/(report+'.json')).is_file():
            from check_epp import check as check_routes
            summary[report] = check_routes(json.loads((root/(report+'.json')).read_text()))
    if (root/'autoscale.json').is_file():
        from check_scaling import check
        summary['autoscale'] = check(json.loads((root/'autoscale.json').read_text()))
    print(json.dumps(summary, indent=2))
