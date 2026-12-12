import json,sys,time
from urllib.request import urlopen,Request
from transformers import AutoTokenizer
from cypher_lab import read_jsonl,write_jsonl,messages,output_query
tok=AutoTokenizer.from_pretrained('mlx',local_files_only=True)
rows=[]
for x in read_jsonl(sys.argv[1]):
    chat=messages(x['schema'],x['question'])
    if '--guided' in sys.argv:
        chat[0]['content']+=' Preserve exact package@version in snapshot and use root:true for traversal from that release. Return count(DISTINCT d.package) for the number of package names, not a list. For a sorted list of distinct package names use RETURN DISTINCT d.package ORDER BY d.package; there is no name property. Preserve the requested hop limit.'
    prompt=tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    request=Request('http://127.0.0.1:18089/completion',data=json.dumps(dict(prompt=prompt,n_predict=112,temperature=0,top_k=1,cache_prompt=True,stop=['<|im_end|>'])).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic()
    with urlopen(request,timeout=180) as resp: out=json.load(resp)
    rows.append(dict(id=x['instance_id'],question=x['question'],generated=("" if out.get("stopped_limit") else output_query(out['content'])),reference=x['cypher'],ordered=x.get('ordered',False),seconds=time.monotonic()-start,**({'expected_rows':x['expected_rows']} if 'expected_rows' in x else {})))
    write_jsonl(sys.argv[2],rows)
    print(rows[-1]['id'],round(rows[-1]['seconds'],2),flush=True)
