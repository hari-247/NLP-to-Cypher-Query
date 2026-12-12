"""Expand the focused set while preserving its operation mix and frozen holdout."""
import json,random,re,hashlib
from collections import Counter
from pathlib import Path
from cypher_lab import messages,read_jsonl,write_jsonl
from dependency_cases import graph
from dependency_training import candidates

root=Path('data/deps')
old=read_jsonl('data/focus/train-gold.jsonl')
val=read_jsonl('data/focus/valid-gold.jsonl')
schema=Path('dependency-schema.txt').read_text()
def kind(q):
    if q.startswith(('How many','Give the total','From')): return 'count'
    if q.startswith(('List the distinct','Show all')): return 'list'
    return 'other'
def rec(q,c,r):
    return dict(question=q,query=c,rows=r)
rng=random.Random(426)
sources=[]
items={'count':[],'list':[],'other':[]}
for line in Path('train-snapshots.tsv').read_text().splitlines():
    pack,ver=line.split()
    snap=f'{pack}@{ver}'
    assert pack not in {'chalk','axios','debug','eslint','mkdirp'}
    try:
        payload=json.loads((root/f'{snap}.json').read_text())
        ns,es=graph(snap,payload)
    except (OSError,ValueError,KeyError) as e:
        print(f'Skipping {snap}: {type(e).__name__}')
        continue
    if len(ns)<3 or len(ns)>500: continue
    sources.append(snap)
    for q,c,rows in candidates(payload):
        if q.startswith('How many'):
            h=re.search(r'within (\d+) hops',q).group(1)
            for text in [q,f'Give the total number of unique dependency package names within {h} hops of {snap}.',
                     f'From {snap}, how many different packages can be reached in at most {h} dependency steps? Return one number.']:
                items['count'].append(rec(text,c,rows))
        elif q.startswith('List the distinct'):
            items['list'].append(rec(q,c,rows))
        elif q.startswith('For') or 'shortest' in q:
            items['other'].append(rec(q,c,rows))
sizes=Counter(kind(x['question']) for x in old)
expanded=list(old)
for op in sizes:
    pool=items[op]
    rng.shuffle(pool)
    assert len(pool)>=4*sizes[op], (op,len(pool),sizes[op])
    expanded.extend(pool[:4*sizes[op]])
keys=lambda rows:{x['question'].strip().casefold() for x in rows}
assert len(expanded)==len(keys(expanded))==340
assert keys(expanded).isdisjoint(keys(val))
assert keys(expanded).isdisjoint(keys(read_jsonl('data/deps/paraphrase-holdout.jsonl')))
out=Path('data/focus5');out.mkdir(exist_ok=True)
# Stable initial data order before the MLX seed-dependent shuffle.
rng.shuffle(expanded)
write_jsonl(out/'train-gold.jsonl', expanded)
write_jsonl(out/'train.jsonl',({ 'messages': messages(schema,x['question'])+[{'role':'assistant','content':x['query']}] } for x in expanded))
(out/'valid.jsonl').write_bytes(Path('data/focus/valid.jsonl').read_bytes())
(out/'valid-gold.jsonl').write_bytes(Path('data/focus/valid-gold.jsonl').read_bytes())
used=sorted(set(re.findall(r'snapshot: "([^"]+)"',' '.join(x['query'] for x in expanded))))
def manifest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=dict(train=len(expanded),validation=len(val),unique_queries=len({r['query'] for r in expanded}),
            prior_unique_queries=len({r['query'] for r in old}),train_by_type=dict(Counter(kind(r['question']) for r in expanded)),
            evaluated_snapshots=used,check_source_snapshots=sources,
            holdout_sha256=manifest('data/deps/paraphrase-holdout.jsonl'),train_sha256=manifest(out/'train.jsonl'))
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
