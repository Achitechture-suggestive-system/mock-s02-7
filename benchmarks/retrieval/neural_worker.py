"""Measure real hybrid retrieval with a warm corpus embedding cache."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--kb',type=Path,required=True)
parser.add_argument('--model',type=Path,required=True)
parser.add_argument('--mode',choices=['baseline','prepared'],required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
sys.path.insert(0,str(args.repo/'src'))
from arch_context_pipeline import pipeline as p
spec=importlib.util.spec_from_file_location('experiment',args.repo/'experiments/rrf-vs-bge/evaluate.py')
experiment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
cases=experiment.CASES[::5]
assert len(cases)==12
model=p.SentenceTransformerEmbeddingProvider(str(args.model),batch_size=32)
embedding=experiment.CachedEmbeddingProvider(model)
units,_=p.build_evidence_units(args.kb,p.read_json(args.kb/'derived/retrieval/production-index.json'))
embedding.encode([str(u['text']) for u in units])
calls=[]
real_encode=model.encode
def counted_encode(texts):
    calls.append(len(texts))
    return real_encode(texts)
model.encode=counted_encode
digests=[]
hits=0
cpu0=time.process_time()
t0=time.perf_counter()
corpus=p.prepare_corpus(args.kb) if args.mode=='prepared' else None
for n,(target,domain,source,paraphrase) in enumerate(cases):
    qid=f'NEURAL-{n:02d}'
    normalized=experiment.make_input(qid,paraphrase)
    kwargs={'prepared_corpus':corpus} if corpus is not None else {}
    result=p.retrieve(args.kb,normalized,top_k=10,semantic_provider=embedding,**kwargs)
    query=next(q for q in result['queries'] if q['query_id']==qid)
    hits+=target in [e['evidence_id'] for e in query['evidence'][:5]]
    digests.append(hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest())
elapsed=(time.perf_counter()-t0)*1000
cpu=(time.process_time()-cpu0)*1000
assert len(calls)==13 and all(n==1 for n in calls),calls
report={'mode':args.mode,'inputs':12,'elapsed_ms':elapsed,'cpu_ms':cpu,
    'uncached_query_model_batches':len(calls),'uncached_query_model_texts':sum(calls),
    'target_hits_at_5':hits,'complete_output_digests':digests,
    'scope':'Real ALBERT sentence embeddings + lexical BM25F + RRF; model weights and corpus embeddings warmed equally before timing. Actual query encoding remains uncached; common context query is reused. Includes snapshot preparation and full-result hashing. No BGE reranking, generation or production-latency claim.'}
args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='complete_output_digests'}))
