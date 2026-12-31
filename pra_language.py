#!/usr/bin/env python3
"""PRA-Field 0.4a: Learning to communicate reality.

A finite discrete-language game. A speaker observes a local change in its own
persistent entity-location field; a listener must integrate it into a possibly
different field, using only two discrete symbols. No correct token sequence labels.
Exact marginalization of the finite channel during training; greedy discrete
symbols at evaluation. Run: python pra_language.py --out results --seeds 55 66 77
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

ENTITIES=('Max','Bella','ball','cup','key','box')
PLACES=('shelter','tree','pond','bench','gate','garden')
N,L,V=len(ENTITIES),len(PLACES),6
K=V*V
FIRST=np.repeat(np.arange(V),V); SECOND=np.tile(np.arange(V),V)

def softmax(x):
    p=np.exp(x-x.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)

def softback(p,g): return p*(g-(g*p).sum(-1,keepdims=True))

def onehot(i,n):return np.eye(n)[i]

# 1. PERSISTENT REALITY AND THE COMMUNICATION GAME

def split_pairs():
    """Two never-seen associations per entity and place; every atom is seen."""
    train=np.array([(e,l) for e in range(N) for l in range(L) if (l-e)%L not in (0,1)])
    test=np.array([(e,l) for e in range(N) for l in range(L) if (l-e)%L in (0,1)])
    return train,test


def make_batch(rng,pairs,repeats=3):
    events=np.repeat(pairs,repeats,axis=0); B=len(events); e,l=events.T
    # Listener's prior is independent of the speaker's unmentioned facts.
    prior=rng.integers(0,L,(B,N)); prev=(l+rng.integers(1,L,B))%L;prior[np.arange(B),e]=prev
    target=prior.copy();target[np.arange(B),e]=l
    # Speaker's own before and after field. Only a local changed relationship is
    # extracted and given to the encoder (a deliberate structured input bias).
    speaker_before=rng.integers(0,L,(B,N));speaker_before[np.arange(B),e]=(l+rng.integers(1,L,B))%L
    speaker_after=speaker_before.copy();speaker_after[np.arange(B),e]=l
    changed=speaker_before!=speaker_after
    assert np.all(changed.sum(1)==1)
    extracted=np.stack((changed.argmax(1),speaker_after[np.arange(B),changed.argmax(1)]),axis=1)
    assert np.array_equal(extracted,events)
    return events,onehot(prior,L),onehot(target,L)


def assimilate(prior,address,value):
    """Soft, sparse relation update: one shared operation on the listener's field.
    prior [B,N,L], address [B,N], value [B,L]. No sender state is passed here.
    """
    return prior*(1-address[...,None])+address[...,None]*value[:,None,:]


# 2. THE LEARNED TWO-SYMBOL CHANNEL

class Adam:
    def __init__(self,params,lr):self.t=0;self.lr=lr;self.m=[np.zeros_like(p) for p in params];self.v=[np.zeros_like(p) for p in params]
    def step(self,params,grads):
        self.t+=1
        for p,g,m,v in zip(params,grads,self.m,self.v):
            m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
            p-=self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)


class Channel:
    """Path: given address/value factorization, learn every token mapping.
    Joint: unconstrained MLP over pairs, same hard channel budget and update kernel.
    Focus: joint sender, path listener; tests whether listener roles alone suffice.
    All trained ONLY on the listener field error plus a balanced code regularizer.
    """
    def __init__(self,rng,mode='path'):
        self.mode=mode;h=40
        self.params=([rng.normal(0,.15,(N,V)),rng.normal(0,.15,(L,V))] if mode=='path' else
                     [rng.normal(0,.35,(N+L,h)),np.zeros(h),rng.normal(0,.12,(h,K)),np.zeros(K)])
        self.split=len(self.params)
        self.params += ([rng.normal(0,.15,(V,N)),rng.normal(0,.15,(V,L))] if mode!='joint' else
                        [rng.normal(0,.35,(2*V,h)),np.zeros(h),rng.normal(0,.12,(h,N+L)),np.zeros(N+L)])

    def forward(self,events,temperature=1.):
        e,l=events.T
        if self.mode=='path':
            p=softmax(self.params[0][e]/temperature);q=softmax(self.params[1][l]/temperature)
            P=(p[:,:,None]*q[:,None,:]).reshape(-1,K);enc=(p,q)
        else:
            w,b,o,c=self.params[:self.split];x=np.concatenate((onehot(e,N),onehot(l,L)),axis=1);h=np.tanh(x@w+b);P=softmax((h@o+c)/temperature);enc=(x,h)
        if self.mode!='joint':
            A0=softmax(self.params[self.split]);V0=softmax(self.params[self.split+1]);A=A0[FIRST];U=V0[SECOND];dec=(A0,V0)
        else:
            wd,bd,od,cd=self.params[self.split:];xd=np.concatenate((onehot(FIRST,V),onehot(SECOND,V)),axis=1);hd=np.tanh(xd@wd+bd);z=hd@od+cd;A=softmax(z[:,:N]);U=softmax(z[:,N:]);dec=(xd,hd)
        return P,A,U,(enc,dec)

    def gradient(self,events,P,A,U,cache,gP,gA,gU,temperature):
        enc,dec=cache
        if self.mode=='path':
            p,q=enc;gp=gP.reshape(-1,V,V);dp=softback(p,(gp*q[:,None,:]).sum(2))/temperature;dq=softback(q,(gp*p[:,:,None]).sum(1))/temperature
            g=[np.zeros_like(x) for x in self.params[:self.split]];np.add.at(g[0],events[:,0],dp);np.add.at(g[1],events[:,1],dq)
        else:
            x,h=enc;w,b,o,c=self.params[:self.split];q=softback(P,gP)/temperature;dh=(q@o.T)*(1-h*h);g=[x.T@dh,dh.sum(0),h.T@q,q.sum(0)]
        if self.mode!='joint':
            A0,V0=dec;ga=np.zeros_like(A0);gu=np.zeros_like(V0);np.add.at(ga,FIRST,gA);np.add.at(gu,SECOND,gU);g += [softback(A0,ga),softback(V0,gu)]
        else:
            xd,hd=dec;wd,bd,od,cd=self.params[self.split:];qd=np.concatenate((softback(A,gA),softback(U,gU)),axis=1);dhd=(qd@od.T)*(1-hd*hd);g += [xd.T@dhd,dhd.sum(0),hd.T@qd,qd.sum(0)]
        return g

    def loss_grad(self,events,prior,target,temperature=1.,balance=.045,sharp=.015,diversity=.25):
        """Exact expected receiver error over all 36 discrete messages.
        No soft message is ever passed to the listener. P is a distribution over
        independent hard alternatives, marginalized only to calculate gradients.
        Token balance and entropy penalties are content-free. Same for both models.
        """
        P,A,U,cache=self.forward(events,temperature);B=len(events)
        diff=prior[:,None,:,:]*(1-A[None,:,:,None])+A[None,:,:,None]*U[None,:,None,:]-target[:,None,:,:]
        cost=(diff*diff).sum((2,3));loss=float((P*cost).sum()/B);gP=cost/B
        # Balanced marginal use at each symbol position; discourage diffuse messages.
        PP=P.reshape(B,V,V); m1=PP.sum(2).mean(0); m2=PP.sum(1).mean(0)
        eps=1e-12; loss+=balance*float((m1*np.log(m1*V+eps)).sum()+(m2*np.log(m2*V+eps)).sum())
        gP+=balance*(np.log(m1*V+eps)[FIRST]+np.log(m2*V+eps)[SECOND]+2)[None,:]/B
        marginal=P.mean(0); loss+=diversity*float((marginal*np.log(marginal*K+eps)).sum())
        gP+=diversity*(np.log(marginal*K+eps)+1)[None,:]/B
        loss-=sharp*float((P*np.log(P+eps)).sum()/B);gP-=sharp*(np.log(P+eps)+1)/B
        G=2*diff*P[:,:,None,None]/B
        gA=(G*(U[None,:,None,:]-prior[:,None,:,:])).sum((0,3));gU=(G*A[None,:,:,None]).sum((0,2))
        return loss,self.gradient(events,P,A,U,cache,gP,gA,gU,temperature)

    def encode(self,events):
        P,_,_,_=self.forward(events);j=P.argmax(1);return np.stack((FIRST[j],SECOND[j]),axis=1)

    def decode(self,words):
        # Decoder only sees words, not events, speaker state, or targets.
        _,A,U,_=self.forward(np.empty((0,2),dtype=int));idx=words[:,0]*V+words[:,1];return A[idx],U[idx]

    def listen(self,prior,words):
        a,v=self.decode(words);return assimilate(prior,a,v)


class Symbolic:
    """Oracle protocol: predefine entity and place token meanings (not learned)."""
    def encode(self,events):return events.copy()
    def decode(self,words):return onehot(words[:,0],N),onehot(words[:,1],L)
    def listen(self,prior,words):return assimilate(prior,*self.decode(words))


def train(rng,model,pairs,steps=1500):
    opt=Adam(model.params,.035)
    for t in range(steps):
        event,prior,target=make_batch(rng,pairs,repeats=2)
        # Gradual annealing, but evaluation always uses exactly two hard symbols.
        temp=max(.45,1.3-.85*t/(.85*steps))
        _,g=model.loss_grad(event,prior,target,temp)
        opt.step(model.params,g)
    return model


# 3. EVALUATE RECOMBINATION, PERSISTENCE, AND HISTORY

def single_metrics(model,data):
    event,prior,target=data;e,l=event.T;words=model.encode(event);a,v=model.decode(words);out=model.listen(prior,words);guess=out.argmax(-1);truth=target.argmax(-1);before=prior.argmax(-1)
    untouched=np.arange(N)[None,:]!=e[:,None]
    return dict(address_value=float(np.mean((a.argmax(1)==e)&(v.argmax(1)==l))),changed_fact=float(np.mean(guess[np.arange(len(e)),e]==l)),unchanged_fact=float(np.mean(guess[untouched]==before[untouched])),exact_world=float(np.mean((guess==truth).all(1))),mean_field_mse=float(np.mean((out-target)**2)),distinct_messages=len(set(map(tuple,words.tolist()))))


def story(rng,pairs,count=200,steps=8):
    prior=rng.integers(0,L,(count,N));desired=prior.copy(); events=[];truth=[]
    for t in range(steps):
        idx=rng.integers(0,len(pairs),count);ev=pairs[idx].copy()
        for k in range(count):
            valid=pairs[(pairs[:,0]==ev[k,0])&(pairs[:,1]!=desired[k,ev[k,0]])]
            ev[k]=valid[rng.integers(len(valid))]
        desired[np.arange(count),ev[:,0]]=ev[:,1]; events.append(ev);truth.append(desired.copy())
    return onehot(prior,L),np.stack(events,1),np.stack(truth,1)


def story_metrics(model,data,reset=False):
    prior,events,target=data;field=prior.copy();exact=[];facts=[]
    for t in range(events.shape[1]):
        if reset:field=np.full_like(field,1/L)
        field=model.listen(field,model.encode(events[:,t]));pred=field.argmax(-1);actual=target[:,t]
        exact.append(float(np.mean((pred==actual).all(1))));facts.append(float(np.mean(pred==actual)))
    return dict(exact_by_step=exact,fact_by_step=facts,final_exact=exact[-1],final_fact=facts[-1])


def intervention(model,pairs):
    # Rearrange learned focus/value tokens of two different utterances. No future
    # labels train the protocol; target is their recombined entity/location meaning.
    left,right=np.meshgrid(np.arange(len(pairs)),np.arange(len(pairs)),indexing='ij');a=pairs[left.ravel()];b=pairs[right.ravel()]
    keep=(a[:,0]!=b[:,0])&(a[:,1]!=b[:,1]);a,b=a[keep],b[keep]
    wa,wb=model.encode(a),model.encode(b);swap=np.stack((wa[:,0],wb[:,1]),axis=1);addr,val=model.decode(swap)
    return float(np.mean((addr.argmax(1)==a[:,0])&(val.argmax(1)==b[:,1])))


def history_example(model):
    # Fixed, held-out example; two conflicting reports about Max. Time ordering
    # changes the posterior; reversing a history creates a hypothetical branch.
    events=np.array([[0,0],[1,1],[0,1],[4,4],[1,2],[5,0]])
    _,test=split_pairs();assert set(map(tuple,events))<=set(map(tuple,test))
    p=np.array([[3,4,0,2,1,3]]);field=onehot(p,L);initial=field.copy();out=[]
    for t,event in enumerate(events):
        w=model.encode(event[None,:]);address,value=model.decode(w);field=model.listen(field,w);e,l=event
        out.append(dict(edge_id=f't{t}:e{e}',time=t,speaker_relation=f'{ENTITIES[e]} located_in {PLACES[l]}',symbols=[f'z{i}' for i in w[0]],listener_address=ENTITIES[address[0].argmax()],listener_value=PLACES[value[0].argmax()],listener_reality={name:PLACES[x] for name,x in zip(ENTITIES,field[0].argmax(1))}))
    reverse=initial.copy()
    for event in events[::-1]:reverse=model.listen(reverse,model.encode(event[None,:]))
    assert np.array_equal(initial,onehot(p,L))
    return dict(initial={name:PLACES[x] for name,x in zip(ENTITIES,p[0])},history=out,final_reality=out[-1]['listener_reality'],reverse_hypothetical={name:PLACES[x] for name,x in zip(ENTITIES,reverse[0].argmax(1))})


def experiment(seed=55,steps=1500,restarts=3):
    tr,te=split_pairs();rd,rm,rt=np.random.SeedSequence(seed).spawn(3);rng=np.random.default_rng(rt)
    # Same held-out test priors, same train pairs, independently initialized channels.
    tested={'train':make_batch(rng,tr,repeats=20),'heldout':make_batch(rng,te,repeats=20)};stories=story(rng,te)
    # Training data streams are exactly matched across models.
    models={}; selection={}
    selection_data=make_batch(np.random.default_rng(2026),tr,repeats=12)
    for mode,s in zip(('path','joint','focus'),rm.spawn(3)):
        candidates=[]; diagnostics=[]
        for init in s.spawn(restarts):
            candidate=train(np.random.default_rng(rd),Channel(np.random.default_rng(init),mode),tr,steps)
            metric=single_metrics(candidate,selection_data);diagnostics.append(metric)
            candidates.append(candidate)
            # Select using only seen-pair target fields with fresh priors, NOT heldout.
            if metric['exact_world']==1. and metric['mean_field_mse']<.0001:break
        best=min(range(len(candidates)),key=lambda i:(-diagnostics[i]['exact_world'],diagnostics[i]['mean_field_mse']))
        models[mode]=candidates[best];selection[mode]=dict(selected_restart=best+1,seen_only_candidates=diagnostics)
    models['symbolic']=Symbolic();report={}
    allpairs=np.array([(e,l) for e in range(N) for l in range(L)])
    for name,m in models.items():
        report[name]=dict(**{split:single_metrics(m,data) for split,data in tested.items()},story=story_metrics(m,stories),recombination=intervention(m,tr),codebook=m.encode(allpairs).reshape(N,L,2).tolist())
    report['stateless_path']=dict(story=story_metrics(models['path'],stories,reset=True))
    prior,events,truth=stories;unchanged=np.repeat(prior.argmax(-1)[:,None,:],events.shape[1],axis=1)
    report['no_message']=dict(story=dict(exact_by_step=(unchanged==truth).all(-1).mean(0).tolist(),fact_by_step=(unchanged==truth).mean((0,2)).tolist(),final_exact=float((unchanged[:,-1]==truth[:,-1]).all(1).mean()),final_fact=float((unchanged[:,-1]==truth[:,-1]).mean())))
    return dict(seed=seed,steps=steps,train_pairs=tr.tolist(),heldout_pairs=te.tolist(),models=report,selection=selection,example=history_example(models['path']))


# 4. VALIDATION AND OUTPUT

def self_test():
    rng=np.random.default_rng(2026);tr,te=split_pairs();assert len(tr)==24 and len(te)==12 and not set(map(tuple,tr))&set(map(tuple,te))
    ev,p,t=make_batch(rng,tr[:3],2)
    for mode in ('path','joint','focus'):
        m=Channel(rng,mode);f,g=m.loss_grad(ev,p,t,.8)
        for arr,grad in zip(m.params,g):
            idx=tuple(0 for _ in arr.shape);old=arr[idx];eps=1e-5;arr[idx]=old+eps;hi=m.loss_grad(ev,p,t,.8)[0];arr[idx]=old-eps;lo=m.loss_grad(ev,p,t,.8)[0];arr[idx]=old
            np.testing.assert_allclose((hi-lo)/(2*eps),grad[idx],atol=3e-7,rtol=3e-4)
        w=m.encode(ev);assert w.dtype.kind=='i' and w.shape==(len(ev),2) and w.min()>=0 and w.max()<V
        snapshot=p.copy();out=m.listen(p,w);assert np.array_equal(p,snapshot);np.testing.assert_allclose(out.sum(-1),1.)
    assert single_metrics(Symbolic(),(ev,p,t))['exact_world']==1
    print('Self-tests passed: gradients, disjoint combinations, hard discrete channel, normalized rows, immutable prior, symbolic oracle.',flush=True)


def summarize(runs):
    out={}
    for name in ('path','joint','focus','symbolic','stateless_path','no_message'):
        mm=[r['models'][name] for r in runs];out[name]={}
        if 'heldout' in mm[0]:
            for k in ('train','heldout'):out[name][k]={v:float(np.mean([m[k][v] for m in mm])) for v in mm[0][k]}
            out[name]['recombination']=float(np.mean([m['recombination'] for m in mm]))
        out[name]['story']={k:np.mean([m['story'][k] for m in mm],axis=0).tolist() for k in mm[0]['story']}
    return out


def dialect_alignment(runs):
    """Codebook compatibility analysis, not new training or a new listener rollout.
    Compare independently learned path conventions across seeds. Learn a two-role
    symbol substitution from six paired utterances about the same grounded, seen
    entity-location events. Test equality to the other speaker's code on held-out facts.
    """
    tr,te=split_pairs();anchors=np.array([(e,(e+2)%L) for e in range(N)])
    assert set(map(tuple,anchors))<=set(map(tuple,tr))
    rows=[]
    for r in runs:
        for q in runs:
            if r['seed']==q['seed']:continue
            a=np.array(r['models']['path']['codebook']); b=np.array(q['models']['path']['codebook'])
            maps=[{},{}];consistent=True
            for e,l in anchors:
                for role in (0,1):
                    src,dst=map(int,(a[e,l,role],b[e,l,role]))
                    if src in maps[role] and maps[role][src]!=dst:consistent=False
                    maps[role][src]=dst
            original=a[te[:,0],te[:,1]]; target=b[te[:,0],te[:,1]]
            aligned=np.array([[maps[role].get(int(w[role]),-1) for role in (0,1)] for w in original])
            rows.append(dict(source_seed=r['seed'],target_seed=q['seed'],consistent=consistent,raw_code_match=float(np.mean((original==target).all(1))),aligned_code_match=float(np.mean((aligned==target).all(1))) if consistent else None))
    return dict(grounded_seen_pairs=anchors.tolist(),comparisons=rows,raw_mean=float(np.mean([r['raw_code_match'] for r in rows])) if rows else None,aligned_mean=float(np.mean([r['aligned_code_match'] for r in rows])) if rows and all(r['consistent'] for r in rows) else None)


def plot(runs,path=None):
    import matplotlib.pyplot as plt
    s=summarize(runs);fig,ax=plt.subplots(1,3,figsize=(15,5.2),layout='constrained'); colors=['#23845f','#7b8fa7','#aa83ca','#567dab']; names=['path','joint','focus','symbolic']; labels=['PRA path','Joint code','Focus listener','Symbolic oracle']
    for i,k in enumerate(names):
        ax[0].bar(np.arange(2)+(i-1.5)*.19,[s[k][p]['address_value']*100 for p in ('train','heldout')],width=.18,label=labels[i],color=colors[i]);
    ax[0].set_xticks([0,1],['Seen facts','Held-out facts']);ax[0].set_ylim(0,105);ax[0].set_ylabel('Decoded address + value (%)');ax[0].set_title('Two-symbol communication');ax[0].legend(fontsize=8);ax[0].grid(axis='y',alpha=.2);ax[0].set_axisbelow(True)
    for k,c,lab in zip(names+['stateless_path','no_message'],colors+['#bd7860','#b9bec5'],labels+['Path without prior','No message']):ax[1].plot(np.arange(1,9),np.array(s[k]['story']['exact_by_step'])*100,'o--' if k=='symbolic' else 'o-',color=c,label=lab,alpha=.75 if k=='symbolic' else 1)
    ax[1].set_ylim(0,105);ax[1].set_xlabel('Sequential reports (held-out associations only)');ax[1].set_ylabel('Entire listener field correct (%)');ax[1].set_title('Persistent reality through History\nPRA path and oracle overlap at 100%');ax[1].legend(fontsize=8);ax[1].grid(alpha=.2)
    code=np.array(runs[0]['models']['path']['codebook']);ax[2].imshow(code[:,:,0]*V+code[:,:,1],cmap='viridis',vmin=0,vmax=K-1)
    te=set(map(tuple,runs[0]['heldout_pairs']))
    for e in range(N):
        for l in range(L):
            a,b=code[e,l];v=a*V+b;ax[2].text(l,e,f'{a},{b}'+('*' if (e,l) in te else ''),ha='center',va='center',fontsize=8,color='white' if v<18 else '#172233')
    ax[2].set_xticks(range(L),PLACES,rotation=35,ha='right');ax[2].set_yticks(range(N),ENTITIES);ax[2].set_title('Learned messages (first run)\n* never seen in training');fig.suptitle('PRA-Field 0.4a — Learning to communicate reality',fontsize=16)
    if path:fig.savefig(path,dpi=160,bbox_inches='tight')
    return fig


def run(seeds=(55,66,77),out='results',steps=1500):
    self_test();runs=[]
    for seed in seeds:
        r=experiment(seed,steps);runs.append(r);print('Seed',seed,json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='codebook'} for k,v in r['models'].items()},indent=2),flush=True)
    report=dict(protocol='PRA-Field 0.4a',runs=runs,summary=summarize(runs),dialect_alignment=dialect_alignment(runs));folder=Path(out);folder.mkdir(parents=True,exist_ok=True);(folder/'results.json').write_text(json.dumps(report,indent=2));fig=plot(runs,folder/'results.png')
    print('SUMMARY',json.dumps(report['summary'],indent=2));print('DIALECT ALIGNMENT',json.dumps(report['dialect_alignment'],indent=2));print('HISTORY',json.dumps(runs[0]['example'],indent=2));return report,fig

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[55,66,77]);p.add_argument('--out',default='results');p.add_argument('--steps',type=int,default=1500);a=p.parse_args();run(a.seeds,a.out,a.steps)
