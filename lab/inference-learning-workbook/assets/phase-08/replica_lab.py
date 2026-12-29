"""Run two real llm-d-inference-sim processes behind two small teaching pickers."""
import argparse
import json
import select
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


def prompt(group, suffix):
    # Sixteen prefix words and a new word for each request, two complete blocks.
    first = 'X' if group == 'Z' else group
    words = [f'{first}{i}' for i in range(8)] + [f'{group}{i}' for i in range(8, 16)]
    return ' '.join(words + [f'tail{suffix}'])


class Replica:
    def __init__(self, binary, name, delay):
        self.name = name
        self.proc = subprocess.Popen(
            [str(binary.resolve()), '--model=lab', '--mode=echo', '--enable-request-id-headers',
             '--enable-kvcache', '--block-size=8', '--kv-cache-size=2', '--enable-sleep-mode',
             '--max-num-seqs=1', '--hash-seed=42', '--seed=42', f'--time-to-first-token={delay}ms'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={'POD_NAME': name, 'POD_IP':'127.0.0.1', 'VLLM_SERVER_DEV_MODE': '1', 'GOMAXPROCS': '2'})
        self.history = set()

    def close(self):
        self.proc.stdin.close()
        try:
            code = self.proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        if code:
            raise RuntimeError(f'Simulator {self.name} exited with status {code}')

    def call(self, path, method='GET', rid='', payload=None, action=''):
        q = dict(Method=method, Path=path, ID=rid, Action=action,
                 Body=json.dumps(payload) if payload else '')
        self.proc.stdin.write(json.dumps(q)+'\n')
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], 8)[0]:
            raise TimeoutError(path)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('Simulator stopped before replying')
        r = json.loads(line)
        if action != 'background' and r['Status'] != 200:
            raise RuntimeError(r)
        return r

    def metrics(self):
        data = self.call('/metrics')['Body']
        keys = {'running': 'num_requests_running', 'waiting': 'num_requests_waiting',
                'hits': 'prefix_cache_hits', 'queries': 'prefix_cache_queries'}
        values = {}
        for key, metric in keys.items():
            found = [l for l in data.splitlines() if l.startswith('vllm:' + metric)]
            if found:
                assert len(found) == 1, found
                values[key] = int(float(found[0].split()[-1]))
            elif key in ('hits', 'queries'):
                # This build creates the counter series when the first request arrives.
                values[key] = 0
            else:
                raise RuntimeError(f'Missing metric {metric}')
        return values

    def observe(self, predicate):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            counters = self.metrics()
            if predicate(counters):
                return counters
            time.sleep(.01)
        raise RuntimeError(f'Telemetry timeout on {self.name}: {counters}')

    def complete(self, group, rid, action=''):
        body = {'prompt': prompt(group, rid), 'model': 'lab', 'max_tokens': 32, 'stream': False}
        r = self.call('/v1/completions', 'POST', rid, body, action)
        if action == 'background':
            assert r['started'] == rid
            return
        payload = json.loads(r['Body'])
        assert payload['choices'][0]['text'] == body['prompt'], payload
        assert payload['usage']['prompt_tokens'] == 17, payload
        assert r['ID'] == rid and r['Pod'] == self.name, r
        return {'id': rid, 'group': group, 'pod_header': r['Pod'], 'http': r['Status'],
                'echo_matches': True, 'prompt_tokens': payload['usage']['prompt_tokens']}

    def request(self, group, rid):
        before = self.metrics()
        row = self.complete(group, rid)
        after = self.observe(lambda m: m['queries'] == before['queries'] + 17)
        # The counter updater writes queries and hits individually.
        time.sleep(.01)
        after = self.metrics()
        self.history.add(group)
        return dict(row, before=before, after=after, hits=after['hits']-before['hits'])


@contextmanager
def pair(binary, delay=0):
    servers = []
    try:
        for name in ['A', 'B']:
            s = Replica(binary, name, delay)
            servers.append(s)
            assert s.call('/ready')['Status'] == 200
            models = json.loads(s.call('/v1/models')['Body'])
            assert models['data'][0]['id'] == 'lab', models
        yield servers
    finally:
        for s in servers:
            if s.proc.poll() is None:
                s.close()


def compare(binary, policy):
    rows = []
    with pair(binary) as replicas:
        for i, group in enumerate('XXYYXXYYXY'):
            # Break equal affinity by fewer assignments, then by the rotating order.
            order = [replicas[i%2], replicas[(i+1)%2]]
            if policy == 'affinity':
                order.sort(key=lambda r: (group not in r.history,
                             sum(row['pod_header'] == r.name for row in rows)))
            server = order[0]
            expected = 16 if group in server.history else 0
            row = server.request(group, f'{policy}{i+1}')
            rows.append(dict(row, predicted_hits=expected))
    observed = [r['hits'] for r in rows]
    assert observed == ([0]*9+[16] if policy=='roundrobin' else [0,16,0,16,16,16,16,16,16,16]), observed
    return {'policy':policy, 'rows':rows, 'hits':sum(observed),
            'queried':sum(row['prompt_tokens'] for row in rows)}


def pressure(binary, use_load):
    with pair(binary, 300) as (a,b):
        warm = a.request('X', 'warm')
        a.complete('X','hold1','background')
        a.observe(lambda m: m['running'] == 1)
        a.complete('X','hold2','background')
        busy = a.observe(lambda m: m['running'] == m['waiting'] == 1)
        idle = b.metrics()
        # Each outstanding request is assigned a teaching penalty of 12 units.
        scores = {s.name: (12*(m['running']+m['waiting']) if use_load else 0)
                  + (0 if 'X' in s.history else 16)
                  for s,m in [(a,busy),(b,idle)]}
        selected = min((a,b), key=lambda s: scores[s.name])
        # With blind placement the probe shares A's counters with queued traffic.
        # Attribute the total to the group rather than just that request.
        start = time.perf_counter()
        chosen = selected.complete('X','probe')
        elapsed = round(1000*(time.perf_counter()-start),2)
        held = [a.complete('X',rid,'finish') for rid in ['hold1','hold2']]
        drained = a.observe(lambda m: m['running'] == m['waiting'] == 0)
        b_done = b.metrics()
        assert chosen['pod_header']==('B' if use_load else 'A')
        assert drained['queries'] == (51 if use_load else 68)
        assert drained['hits'] == (32 if use_load else 48) and b_done['hits']==0
        return {'warm':warm,'load':{'A':busy,'B':idle}, 'cost':scores,
                'used_load':use_load,'probe_elapsed_ms':elapsed,'configured_delay_ms':300,
                'chosen':chosen,'background':held,'drained':{'A':drained,'B':b_done}}


def transitions(binary):
    with pair(binary) as (a,b):
        rows = [a.request(g, f'case{i}') for i,g in enumerate('XXZZYX')]
        assert [r['hits'] for r in rows] == [0,16,8,16,0,0], rows
        a.call('/sleep','POST')
        sleeping = json.loads(a.call('/is_sleeping')['Body'])['is_sleeping']
        ready = a.call('/ready')['Status']
        assert sleeping and ready == 200
        diverted = b.request('X','divert')
        a.call('/wake_up','POST')
        assert not json.loads(a.call('/is_sleeping')['Body'])['is_sleeping']
        awake = a.request('X','awake')
        assert awake['hits'] == 0
        a.close()
        survivor = b.request('X','alone')
        assert survivor['hits'] == 16
        replacement = Replica(binary,'A2',0)
        try:
            assert replacement.call('/ready')['Status']==200
            after = [replacement.request('X',rid) for rid in ['restart','repeat']]
        finally:
            replacement.close()
        assert [r['hits'] for r in after] == [0,16]
    return dict(prefix=rows,sleeping=sleeping,ready_during_sleep=ready,diverted=diverted,
                awake=awake,survivor=survivor,replacement=after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('binary',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    results = {'simulator':'llm-d-inference-sim v0.8.2','mode':'echo','tokens_per_block':8,
               'blocks_per_replica':2,'transport':'in-memory HTTP per process, JSON lines over pipes',
               'picker':'workbook example, no upstream EPP'}
    for policy in ('roundrobin','affinity'):
        r = compare(args.binary,policy)
        results[policy] = r
        print(policy, ''.join(row['pod_header'] for row in r['rows']), r['hits'], '/', r['queried'])
    for policy in ('load','blind'):
        result = pressure(args.binary, policy=='load')
        results[policy]=result
        print(policy, result['cost'], 'chosen', result['chosen']['pod_header'], result['probe_elapsed_ms'], 'ms')
    results['recovery'] = transitions(args.binary)
    print('prefix test hits', [r['hits'] for r in results['recovery']['prefix']])
    print('replacement hits', [r['hits'] for r in results['recovery']['replacement']])
    args.output.write_text(json.dumps(results,indent=2)+'\n')
