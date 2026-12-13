"""One isolated repeated-corpus lexical-retrieval measurement."""
import argparse
import cProfile
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--kb',type=Path,required=True)
parser.add_argument('--mode',choices=['baseline','prepared'],required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--profile',type=Path)
parser.add_argument('--limit',type=int,default=120)
args=parser.parse_args()
sys.path.insert(0,str(args.repo/'src'))
from arch_context_pipeline import pipeline as p
spec=importlib.util.spec_from_file_location('experiment',args.repo/'experiments/rrf-vs-bge/evaluate.py')
experiment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
queries=[]
for n,(target,domain,source,paraphrase) in enumerate(experiment.CASES,1):
    for variant,query in [('source_vocab',source),('paraphrase',paraphrase)]:
        queries.append(experiment.make_input(f'EVAL-{n:03d}-{variant}',query))
queries=queries[:args.limit]
assert len(queries)==args.limit
config=p.RetrievalConfig(rrf_k=60,candidate_multiplier=5)
counts={'build_evidence_units':0,'build_field_index':0}
original_units=p.build_evidence_units
original_index=p._build_field_index
def counted_units(*a,**kw):
    counts['build_evidence_units']+=1
    return original_units(*a,**kw)
def counted_index(*a,**kw):
    counts['build_field_index']+=1
    return original_index(*a,**kw)
p.build_evidence_units=counted_units
p._build_field_index=counted_index

profile=cProfile.Profile() if args.profile else None
if profile: profile.enable()
started=time.perf_counter()
cpu_started=time.process_time()
prepared=p.prepare_corpus(args.kb,config=config) if args.mode=='prepared' else None
prepare_ms=(time.perf_counter()-started)*1000
latencies=[]
digests=[]
for query in queries:
    t0=time.perf_counter()
    kw={'prepared_corpus':prepared} if prepared is not None else {}
    output=p.retrieve(args.kb,query,top_k=10,config=config,**kw)
    latencies.append((time.perf_counter()-t0)*1000)
    # Retrieval results contain no run-time timestamps. Hash the complete output.
    digests.append(hashlib.sha256(json.dumps(output,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest())
elapsed_ms=(time.perf_counter()-started)*1000
cpu_ms=(time.process_time()-cpu_started)*1000
if profile:
    profile.disable()
    profile.dump_stats(args.profile)
sorted_latencies=sorted(latencies)
result={'mode':args.mode,'queries':len(queries),'elapsed_ms':elapsed_ms,'cpu_ms':cpu_ms,
        'preparation_ms':prepare_ms,'median_query_ms':sorted_latencies[len(latencies)//2],
        'p95_query_ms':sorted_latencies[int((len(latencies)-1)*.95)],
        'preparation_calls':counts,'output_digests':digests,
        'scope':'Same fixed KB and constructed queries; lexical retrieval only. Includes corpus preparation and output hashing; excludes imports, embedding inference, reranking and generation.'}
args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='output_digests'}))
