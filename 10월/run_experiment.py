"""SciQ frozen-representation W2S controlled pilot. See README.md."""
import argparse, copy, csv, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def preprocess(ds, nweak, ncandidate, nval, ntest, seed):
    # Split ORIGINAL questions first. Exactly one positive and one negative per question.
    rng = random.Random(seed)
    rows = list(ds['train']); rng.shuffle(rows)
    if nweak + ncandidate > len(rows):
        raise ValueError('Not enough training questions')
    parts = {'weak': rows[:nweak], 'candidate': rows[nweak:nweak+ncandidate],
             'selection': list(ds['validation'])[:nval], 'test': list(ds['test'])[:ntest]}
    result = {}
    seen = set()
    for name, questions in parts.items():
        result[name] = []
        for i, q in enumerate(questions):
            # Remove cross-split duplicates, including duplicate wording.
            key = q['question'].strip().lower()
            if key in seen: continue
            seen.add(key)
            answers = [(q['correct_answer'], 1), (q[f'distractor{rng.randint(1,3)}'], 0)]
            for answer, y in answers:
                result[name].append({'question_id': f'{name}_{i}', 'text':
                    f"Question: {q['question']}\nCandidate answer: {answer}\nIs this answer correct?", 'label': y})
    return result


def extract(parts, model_id, batch, length, device):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = 'right'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    result = {}
    with torch.inference_mode():
        for name, rows in parts.items():
            vectors = []
            for start in range(0, len(rows), batch):
                inputs = tok([r['text'] for r in rows[start:start+batch]], padding=True,
                             truncation=True, max_length=length, return_tensors='pt').to(device)
                h = model(**inputs).last_hidden_state
                # Last non-padding token, suitable for the default causal GPT-2 models.
                idx = inputs['attention_mask'].sum(1)-1
                z = h[torch.arange(len(h), device=device), idx]
                vectors.append(F.normalize(z.float(), dim=-1).cpu())
            result[name] = torch.cat(vectors)
            print(f'{model_id}: {name} {result[name].shape}', flush=True)
    del model
    if device.startswith('cuda'): torch.cuda.empty_cache()
    return result


def fit(initial, x, target, steps, batch, lr, seed):
    seed_all(seed)
    model = copy.deepcopy(initial)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        idx = torch.randint(len(x), (min(batch, len(x)),))
        loss = F.binary_cross_entropy_with_logits(model(x[idx]).squeeze(-1), target[idx])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x).squeeze(-1)
    return {'loss': F.binary_cross_entropy_with_logits(logits,y).item(),
            'accuracy': ((logits >= 0) == (y >= .5)).float().mean().item()}


def trial_scores(initial, x, pseudo, vx, vy, lr):
    # Exact one-step SGD on a linear head. Each trial uses IDENTICAL initial weights.
    w = initial.weight.detach().flatten(); b = initial.bias.detach().flatten()[0]
    base_logits = vx @ w + b
    base = F.binary_cross_entropy_with_logits(base_logits, vy)
    scores = []
    with torch.no_grad():
        residual = torch.sigmoid(x @ w+b)-pseudo
        for i in range(len(x)):
            new_logits = base_logits-lr*residual[i]*(vx @ x[i]+1)
            scores.append((F.binary_cross_entropy_with_logits(new_logits, vy)-base).item())
    return np.array(scores) # positive = harmful in this local probe


def matched_random(labels, pseudo, keep, seed):
    # Match BOTH true class and weak correctness, hence exact label accuracy and class balance.
    rng = np.random.default_rng(seed); selected=[]
    correct = (pseudo >= .5) == (labels >= .5)
    for y in (0,1):
        for c in (False,True):
            pool=np.flatnonzero((labels == y)&(correct == c))
            count=int(((labels[keep] == y)&(correct[keep] == c)).sum())
            selected.extend(rng.choice(pool,count,replace=False).tolist())
    return np.array(sorted(selected), dtype=int)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weak-model', default='gpt2')
    p.add_argument('--strong-model', default='gpt2-medium')
    for key,val in [('nweak',2000),('ncandidate',1000),('nval',200),('ntest',1000),
                    ('steps',1000),('batch',64),('embed-batch',8),('max-length',192)]:
        p.add_argument('--'+key,type=int,default=val)
    p.add_argument('--lr',type=float,default=.1)
    p.add_argument('--trial-lr',type=float,default=.1)
    p.add_argument('--remove-fraction',type=float,default=.2)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--split-seed',type=int,default=123)
    p.add_argument('--out',default='results')
    a=p.parse_args()
    if not 0<a.remove_fraction<1: p.error('remove-fraction must be between 0 and 1')
    from datasets import load_dataset
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    parts=preprocess(load_dataset('allenai/sciq'),a.nweak,a.ncandidate,a.nval,a.ntest,a.split_seed)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    (out/'splits.json').write_text(json.dumps(parts,indent=2))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Feature extraction device:',device,flush=True)
    # Heavy backbone extraction once; all subsequent heads/probes run on CPU.
    wx=extract(parts,a.weak_model,a.embed_batch,a.max_length,device)
    sx=extract(parts,a.strong_model,a.embed_batch,a.max_length,device)
    ys={k:torch.tensor([r['label'] for r in v],dtype=torch.float32) for k,v in parts.items()}
    torch.save({'weak':wx,'strong':sx,'labels':ys},out/'features.pt')
    records=[]
    for seed in a.seeds:
        seed_all(seed)
        weak=fit(nn.Linear(wx['weak'].shape[1],1),wx['weak'],ys['weak'],a.steps,a.batch,a.lr,seed)
        with torch.no_grad():
            probs=torch.sigmoid(weak(wx['candidate']).squeeze(-1))
            pseudo=(probs>=.5).float() # HARD labels: accuracy matching has a clear interpretation.
        seed_all(seed+10000)
        initial=nn.Linear(sx['candidate'].shape[1],1)
        # Warm start on weak labels, no gold student labels. Avoid ranking from a random head.
        initial=fit(initial,sx['candidate'],pseudo,max(1,a.steps//10),a.batch,a.lr,seed)
        torch.save({'weak_head':weak.state_dict(),'strong_probe_head':initial.state_dict()},out/f'heads_{seed}.pt')
        scores=trial_scores(initial,sx['candidate'],pseudo,sx['selection'],ys['selection'],a.trial_lr)
        nkeep=max(1,int(len(scores)*(1-a.remove_fraction)))
        keep=np.sort(np.argsort(scores,kind='stable')[:nkeep])
        random_keep=matched_random(ys['candidate'].numpy(),pseudo.numpy(),keep,seed)
        with (out/f'samples_{seed}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['index','question_id','gold','pseudo','weak_probability','delta_val_loss','harmful','keep_selected','keep_random'])
            writer.writeheader()
            for i,r in enumerate(parts['candidate']):
                writer.writerow(dict(index=i,question_id=r['question_id'],gold=r['label'],pseudo=int(pseudo[i]),
                    weak_probability=float(probs[i]),delta_val_loss=scores[i],harmful=bool(scores[i]>0),
                    keep_selected=bool(i in keep),keep_random=bool(i in random_keep)))
        weak_test=evaluate(weak,wx['test'],ys['test'])
        for name,idx in [('all',np.arange(len(scores))),('random_matched',random_keep),('low_harm',keep)]:
            model=fit(initial,sx['candidate'][idx],pseudo[idx],a.steps,a.batch,a.lr,seed)
            metric=evaluate(model,sx['test'],ys['test'])
            records.append(dict(seed=seed,condition=name,n=len(idx),
                weak_label_accuracy=float((pseudo[idx]==ys['candidate'][idx]).float().mean()),
                weak_test_accuracy=weak_test['accuracy'],positive_harm_fraction=float((scores>0).mean()),**metric))
            torch.save(model.state_dict(),out/f'strong_head_{seed}_{name}.pt')
            print(records[-1],flush=True)
        # Reference ceiling using same budget, initialization, all candidates with GOLD labels.
        ceiling=fit(initial,sx['candidate'],ys['candidate'],a.steps,a.batch,a.lr,seed)
        records.append(dict(seed=seed,condition='gold_reference',n=len(scores),weak_label_accuracy=1.,
            weak_test_accuracy=weak_test['accuracy'],positive_harm_fraction=float((scores>0).mean()),
            **evaluate(ceiling,sx['test'],ys['test'])))
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    print('Saved:',out.resolve())

if __name__=='__main__': main()
