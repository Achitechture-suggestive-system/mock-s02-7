"""Paired retrieval benchmark against the pinned pre-optimization source."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--baseline-repo', type=Path, required=True)
parser.add_argument('--output', type=Path, default=HERE/'runs')
parser.add_argument('--trials', type=int, default=5)
parser.add_argument('--kb-root', type=Path, required=True)
args = parser.parse_args()
if args.trials < 1:
    parser.error('--trials must be positive')
baseline = args.baseline_repo.resolve()
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env['PYTHONHASHSEED'] = '0'
env.pop('DATABASE_URL', None)
env.pop('NODE_TEST_CONTEXT', None)

def run(command, *, fixture=False):
    child_env = env.copy()
    if fixture:
        child_env['NODE_TEST_CONTEXT'] = 'performance_benchmark'
    return subprocess.check_output([str(x) for x in command], cwd=REPO,
        env=child_env, text=True, encoding='utf-8').strip()

baseline_sha = run(['git', '-C', baseline, 'rev-parse', 'HEAD'])
if baseline_sha != 'd8255dd193cb0acff0b4263ae73fb57400f30af0':
    parser.error('Baseline HEAD must be d8255dd193cb0acff0b4263ae73fb57400f30af0')

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def summarize(pairs):
    before = [p['baseline']['elapsed_ms'] for p in pairs]
    after = [p['optimized']['elapsed_ms'] for p in pairs]
    b, a = statistics.median(before), statistics.median(after)
    return {'trials': len(pairs), 'baseline_median_ms': b, 'optimized_median_ms': a,
        'baseline_range_ms': [min(before), max(before)], 'optimized_range_ms': [min(after), max(after)],
        'median_time_reduction_percent': (1-a/b)*100, 'median_speedup': b/a,
        'paired_speedup_range': [min(x/y for x,y in zip(before,after)), max(x/y for x,y in zip(before,after))],
        'baseline_cpu_median_ms': statistics.median(p['baseline']['cpu_ms'] for p in pairs),
        'optimized_cpu_median_ms': statistics.median(p['optimized']['cpu_ms'] for p in pairs)}

report = {'baseline_commit': baseline_sha,
    'optimized_commit': run(['git', 'rev-parse', 'HEAD']),
    'optimized_worktree_dirty': bool(run(['git', 'status', '--porcelain', '--untracked-files=no'])),
    'environment': {'platform': platform.platform(), 'python': sys.version},
    'protocol': 'Serial fresh child processes; one excluded warmup pair per workload; alternating baseline/optimized order; profiler disabled; stage timing excludes imports and process startup.',
    'source_sha256_lf': {p: hashlib.sha256((REPO/p).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in ['src/arch_context_pipeline/pipeline.py', 'experiments/rrf-vs-bge/evaluate.py']}}

def save():
    (output/'result.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')

def measure(mode, name):
    path = output/f'{name}-{mode}.json'
    run([sys.executable, HERE/'worker.py', '--repo', baseline if mode=='baseline' else REPO,
         '--kb', args.kb_root.resolve(), '--mode', 'baseline' if mode=='baseline' else 'prepared',
         '--output', path])
    return load(path)

def compare(pair):
    before, after = pair['baseline'], pair['optimized']
    assert before['output_digests'] == after['output_digests'], 'Complete retrieval outputs changed'
    assert before['preparation_calls'] == {'build_evidence_units':120,'build_field_index':120}
    assert after['preparation_calls'] == {'build_evidence_units':1,'build_field_index':1}

report['scope'] = '120 constructed queries over a fixed historical KB. Includes corpus preparation and full-result hashing. No embedding, reranking, generation or end-to-end RAG latency claim.'
report['warmup'] = {m: measure(m,'warmup') for m in ['baseline','optimized']}
compare(report['warmup'])
pairs = []
for i in range(args.trials):
    order = ['baseline','optimized'] if i%2==0 else ['optimized','baseline']
    pair = {m:measure(m,f'trial-{i+1}') for m in order}
    compare(pair)
    pairs.append(pair)
    print(f'Pair {i+1}: all 120 complete outputs match', flush=True)
report['pairs'] = pairs
report['summary'] = summarize(pairs)
report['full_output_equivalence'] = True
save()
print(json.dumps(report['summary'], indent=2))
