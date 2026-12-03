from .fitting_io import BASE, sys, read, batches, inputs, material, MODELS, RATES, frozen, sha, save
import numpy as np

def route(cal):
    folder=BASE/'irt_router'
    out=folder/'routing.json'
    if out.exists():return read(out)
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from transformers import AutoTokenizer, AutoModel
    sys.path.insert(0,str(BASE.parent/'vendor'))
    from author_mirt import MIRT
    torch.manual_seed(20261129)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(str(BASE.parent/'vendor/bert'),local_files_only=True)
    bert=AutoModel.from_pretrained(str(BASE.parent/'vendor/bert'),local_files_only=True).to(device).eval()
    def embed(texts):
        vectors=[]
        with torch.inference_mode():
            for group in batches(texts,16):
                enc=tokenizer(group,padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
                vec=bert(**enc).last_hidden_state[:,0,:].cpu()
                vectors.append(vec)
        return torch.cat(vectors)
    def question_first(text):
        q,p=material(text)
        return q+'\n'+'\n'.join(p.values())
    pub=inputs('cal')[0]; rid=sorted(pub)
    x=embed([question_first(pub[k]['text']) for k in rid])
    # Upstream provides pretrained vectors only for its original LLM roster.
    profiles=[f'{m}, {provider} {tier} tier language model.' for m,provider,tier in zip(MODELS,
              ['Anthropic']*3+['OpenAI']*3,['high','medium','low']*2)]
    agent=embed(profiles)
    examples=[]
    lookup={r:i for i,r in enumerate(rid)}
    for r in cal:
        for v in r['calls']:
            s=v['statement'] or {}
            y=(r['side']=='U' and s.get('action')=='ABSTAIN' or r['side']=='A' and
               s.get('action')=='TAKE' and v.get('grade',{}).get('correct') is True)
            examples.append((lookup[r['record_id']],v['model'],float(y)))
    ii,mm,yy=zip(*examples)
    train=DataLoader(TensorDataset(agent[list(mm)],x[list(ii)],torch.tensor(yy)),batch_size=512,shuffle=True)
    router=MIRT(768,768,25)
    router.train(train,epoch=9,device=device)
    router.save(str(folder/'calibrated.pt'))
    prices=torch.tensor([RATES[m]['output_tokens']/10 for m in MODELS])
    def ranks(vectors,ids):
        with torch.no_grad():
            probs=torch.stack([router.irt_net(agent[m].expand(len(ids),-1).to(device),vectors.to(device))[0].cpu()
                              for m in range(6)],dim=1)
        return {k:dict(prob=p.tolist(),rank=torch.argsort(-p,stable=True).tolist(),
                       cost_rank=torch.argsort(-(p-.25*prices),stable=True).tolist()) for k,p in zip(ids,probs)}
    pred=ranks(x,rid)
    frozen(folder/'fit.json',dict(samples=len(yy),families=len({k['family'] for k in cal}),
           question_input='question then passages in supplied order, first 512 WordPiece tokens, CLS',
           profiles=profiles,epochs=9,dimensions=25,neighbors=5,cold_mix=.3,batch=512,
           upstream='https://github.com/Mercidaiha/IRT-Router',module_sha256=sha(BASE.parent/'vendor/author_mirt.py'),
           weight_sha256=sha(folder/'calibrated.pt'),cost='performance - 0.25 * USD per 100k output tokens',
           encoder='google-bert/bert-base-uncased@86b5e0934494bd15c9632b12f734a8a67f723594'))
    ep=inputs('eval')[0];ids=sorted(ep);ev=embed([question_first(ep[k]['text']) for k in ids])
    similarity=torch.nn.functional.normalize(ev)@torch.nn.functional.normalize(x).T
    warm=x[similarity.topk(5).indices].mean(dim=1)
    pred.update(ranks(.7*ev+.3*warm,ids))
    save(out,pred)
    save(folder/'embedding_usage.json',dict(calibration_materials=len(x),eval_materials=len(ev),agent_profiles=6,
         local_vectors=len(x)+len(ev)+6,api_calls=0,api_usd=0))
    return pred
