from pathlib import Path
import argparse
import json
import os
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--baseline-repo',type=Path,required=True)
parser.add_argument('--kb-root',type=Path,required=True)
parser.add_argument('--model-config',type=Path,default=ROOT/'runs/model.json')
parser.add_argument('--output',type=Path,default=ROOT/'runs/neural')
args=parser.parse_args()
OUT=args.output.resolve()
OUT.mkdir(parents=True,exist_ok=True)
model=json.loads(args.model_config.read_text())
before=args.baseline_repo.resolve()
after=ROOT.parents[1]
kb=args.kb_root.resolve()
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=before,text=True).strip()=='d8255dd193cb0acff0b4263ae73fb57400f30af0' 
env=os.environ.copy()
env.update({'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
def measure(mode,name):
    output=OUT/f'neural-{name}-{mode}.json'
    result=subprocess.run([sys.executable,str(ROOT/'neural_worker.py'),'--repo',str(before if mode=='baseline' else after),
        '--kb',str(kb),'--model',model['local_path'],'--mode','baseline' if mode=='baseline' else 'prepared','--output',str(output)],
        env=env,capture_output=True,text=True)
    (OUT/f'neural-{name}-{mode}.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    result.check_returncode()
    return json.loads(output.read_text())
def compare(pair):
    assert pair['baseline']['complete_output_digests']==pair['optimized']['complete_output_digests']
    assert pair['baseline']['target_hits_at_5']==pair['optimized']['target_hits_at_5']
report={'model_id':model['model_id'],'model_revision':model['revision'],
    'baseline_commit':'d8255dd193cb0acff0b4263ae73fb57400f30af0',
    'optimized_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=after,text=True).strip(),
    'protocol':'One excluded warmup pair and three fresh-process pairs with alternating order. 12 English paraphrases sampled every fifth target from the existing fixture; real pinned ALBERT model, warm corpus embeddings, uncached query encoding, four CPU threads. Downloads/imports/model-load/corpus-embedding warmup excluded.'}
report['warmup']={m:measure(m,'warmup') for m in ['baseline','optimized']}
compare(report['warmup'])
pairs=[]
for i in range(3):
    order=['baseline','optimized'] if i%2==0 else ['optimized','baseline']
    pair={m:measure(m,f'trial-{i+1}') for m in order}
    compare(pair)
    pairs.append(pair)
    print(f'Neural pair {i+1}: {pair["baseline"]["elapsed_ms"]:.2f} -> {pair["optimized"]["elapsed_ms"]:.2f} ms; 12 complete outputs match',flush=True)
report['pairs']=pairs
b=statistics.median(p['baseline']['elapsed_ms'] for p in pairs)
a=statistics.median(p['optimized']['elapsed_ms'] for p in pairs)
report['summary']={'baseline_median_ms':b,'optimized_median_ms':a,'time_reduction_percent':(1-a/b)*100,
    'baseline_range_ms':[min(p['baseline']['elapsed_ms'] for p in pairs),max(p['baseline']['elapsed_ms'] for p in pairs)],
    'optimized_range_ms':[min(p['optimized']['elapsed_ms'] for p in pairs),max(p['optimized']['elapsed_ms'] for p in pairs)],
    'target_hits_at_5':pairs[0]['optimized']['target_hits_at_5']}
(OUT/'neural-retrieval.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report['summary'],indent=2))
