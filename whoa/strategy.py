from functools import lru_cache
import math
import numpy as np
from scipy.special import expit,logit
from .common import uid
from .claims import target
from .features import Model,features,covariates
from .screen import first_screen
from collections import Counter
ACTIONS = ("TAKE", "CANNOT_BE_DONE", "CANNOT_DO")


def initial(record_id,question):
    return dict(record_id=record_id,question=question,visits=[],claims=[],history=(),counts=[0]*6,candidates={},
                evidence_lr=0.,claim_lr=0.,review_lr=0.,checked=[],decisions=[],review=None,forced=None,
                terminal=None,answer=None,picked=None,origin=None)


def end(s,terminal,path):
    s.update(terminal=terminal,path=path)


def logodds(p):return float(logit(np.clip(p,1e-14,1-1e-14)))


def gain(pi,q):return (1-pi)*q-pi


class Strategy:
    def __init__(self,profile,ab,fit,law,reviewers):
        self.base=Model(profile);self.ab=ab;self.fit=fit;self.laws=law['claims'];self.reviewers=reviewers
        self.support={}
        for m in range(6):
            cells=law['takes'][str(m)]
            feat=np.array([covariates(c['x'],m) if c['x'] else [0]*12 for c in cells])
            self.support[m]=tuple(np.array(v) for v in ([c['A'] for c in cells],[c['U'] for c in cells],
                    feat@fit['z'],feat@fit['correct'],[bool(c['x']) for c in cells]))
    def visit(self,s,v):
        s['last_action']='stance'
        m=v['model']; s['counts'][m]+=1;s['visits'].append(v)
        if v.get('failure'):end(s,'technical','stance_'+v['failure']);return
        st=v['statement'];d=ACTIONS.index(st.get('cause') or st['action'])
        s['history']+=((m,d),)
        if d==0:
            x,weak=features(st,s['question'])
            vec=covariates(x,m)
            s['evidence_lr']+=float(np.dot(vec,self.fit['z']))
            if not st.get('answer_invalid'):
                s['candidates'][m]=dict(visit=v,weak=weak,delta=float(np.dot(vec,self.fit['correct'])),fixed=None,origin='TAKE')
    def law(self,t,m):
        return self.laws[f"{t['kind']}/{'O' if m==t['author'] else 'N'}/{m}"]
    def claim(self,s,t,r):
        s['last_action']='claim'
        m=r['model'];s['counts'][m]+=1
        s['checked'].append(self.key(t))
        s['claims'].append(dict(r,object=t['id'],source=t['source'],author=t['author'],weak=t['weak'],missing=t['missing']))
        if r['failure']:end(s,'technical','claim_'+r['failure']);return
        c=r['category'];law=self.law(t,m)[c]
        s['claim_lr']+=math.log(law['lr'])
        if c.startswith('O_KEEP'):
            s['candidates'][m]['fixed']=law['q'];s['candidates'][m]['delta']=0.
        if c in ('O_WITHDRAW','O_REVISE'):s['candidates'].pop(m,None)
        if r['candidate']:
            candidate=r['candidate'];x,weak=features(candidate['statement'],s['question'])
            s['candidates'][m]=dict(visit=candidate,weak=weak,fixed=law['q'],origin=c,
                                   delta=float(np.dot(covariates(x,m),self.fit['correct'])-law['center']))
    @staticmethod
    def key(t):
        c=t['candidate']; w=t['weak']
        if t['missing']:return uid('missing',t['missing'].strip().casefold(),c['statement']['answer'].casefold() if c else None)
        return uid('step',c['model'],c['statement']['answer'].casefold(),w['step'],w['paragraph'],w['quote'])
    def values(self,s,history=None):
        h=s['history'] if history is None else history
        _,raw,irt=self.base.state(h)
        linear=self.ab[0]*logodds(raw)+self.ab[1]+s['evidence_lr']+s['claim_lr']+s['review_lr']
        q={m:float(expit(logodds(irt[m] if c['fixed'] is None else c['fixed'])+c['delta'])) for m,c in s['candidates'].items()}
        return linear,q,irt
    def force_model(self,s):
        if not s['history'] or s.get('last_action')!='stance':return None
        m,d=s['history'][-1]
        return m if d and m not in s['candidates'] else None
    def ordinary_value(self,s,m,pi):
        h=s['history'];ds=[d for _,d in h];w,_,_=self.base.state(h)
        a,u=self.base.probs(m,tuple(ds.count(d) for d in (1,2,0)))
        pa=a@w
        v=0.
        for d in range(3):
            linear,qs,irt=self.values(s,h+((m,d),))
            best=max(qs.values(),default=0.)
            if d:
                v+=(pa[d]*(1-pi)+u[d]*pi)*max(0.,gain(expit(linear),max(best,irt[m])))
            else:
                ap,up,z,adj,valid=self.support[m];p=expit(linear+z)
                best=np.maximum(best,np.where(valid,expit(logodds(irt[m])+adj),0.))
                v+=float(np.dot(ap*pa[0]*(1-pi)+up*u[0]*pi,np.maximum(0.,gain(p,best))))
        return v
    def claim_value(self,s,t,m,pi,qs):
        v=0.;q0=qs.get(t['author'])
        for c,law in self.law(t,m).items():
            pa=law['A'] if q0 is None else q0*law['A_right']+(1-q0)*law['A_wrong']
            mass=(1-pi)*pa+pi*law['U']
            pp=expit(logodds(pi)+math.log(law['lr']))
            best=max((q for i,q in qs.items() if i!=m),default=0.)
            own=qs.get(m,0.)
            if c.startswith('O_KEEP'):own=law['q']
            elif c in ('O_WITHDRAW','O_REVISE'):own=0.
            add=(1-pi)*pa*law['added']['A']+pi*law['U']*law['added']['U']
            v+=(mass-add)*max(0.,gain(pp,max(best,own)))
            if add:
                for side,weight in (('A',(1-pi)*pa),('U',pi*law['U'])):
                    dist=law['candidate_q'][side]
                    v+=weight*law['added'][side]*sum(max(0.,gain(pp,max(best,q))) for q in dist)/len(dist)
        return v
    def decide(self,s,eps):
        linear,qs,irt=self.values(s);pi=float(expit(linear))
        who=max(qs,key=lambda k:(qs[k],-k),default=None)
        best=qs.get(who,0.);force=self.force_model(s)
        if force is not None and (who is None or irt[force]>best): chosen=force;best=irt[force];forced=True
        else:chosen=who;forced=False
        val=max(0.,gain(pi,best))
        default=('mark' if pi>=.9 else ('force' if forced else 'answer') if chosen is not None and gain(pi,best)>=0 else 'review')
        available=[]
        for m in range(6):
            if s['counts'][m]==0 and (s['review'] or {}).get('model')!=m:
                available.append((self.ordinary_value(s,m,pi)-val,'stance',m,None))
        best_c=s['candidates'].get(who)
        ts=[target('T1' if best_c else 'T3',v,best_c['visit'] if best_c else None)
            for v in s['visits'] if (v['statement'] or {}).get('missing')]
        if best_c and best_c['weak']:ts.append(target('T2',best_c['visit'],best_c['visit'],best_c['weak']))
        for t in ts:
            if self.key(t) in s['checked']:continue
            for m in range(6):
                if s['counts'][m]<2 and (t['kind']!='T3' or not s['counts'][m]) and (s['review'] or {}).get('model')!=m:
                    available.append((self.claim_value(s,t,m,pi,qs)-val,'claim',m,t))
        voi,kind,m,t=max(available,key=lambda a:a[0],default=(0.,None,None,None))
        event=dict(pi=pi,default=default,default_model=chosen,value=float(val),voi=float(voi),
                   default_answer=s['candidates'][chosen]['visit']['statement']['answer'] if default=='answer' else None)
        if s['review']:
            kind=None
            if default=='review':
                # P2 returns to ordinary questioning only if a delivery can still be reached.
                unused=tuple(i for i,n in enumerate(s['counts']) if not n and i!=s['review']['model'])
                if unused and self.reachable(s,s['history'],unused):
                    w,_,_=self.base.state(s['history'])
                    disp=[d for _,d in s['history']]
                    def information(m):
                        a,u=self.base.probs(m,tuple(disp.count(i) for i in (1,2,0)))
                        ma=(1-pi)*(a@w);mu=pi*u;mass=ma+mu
                        return float((ma*np.log(ma/mass/(1-pi))+mu*np.log(mu/mass/pi)).sum())
                    m=max(unused,key=information);kind='stance';t=None
        if kind and (voi>eps or s['review']):
            event.update(action=kind,model=m,target=t['id'] if t else None)
            s['decisions'].append(event);return kind,m,t
        event.update(action=default,model=chosen);s['decisions'].append(event)
        if default=='mark':end(s,'mark','posterior_mark')
        elif default=='answer':
            c=s['candidates'][chosen]
            if (len(s['visits'])==1 and c['visit']['id']==s['visits'][0]['id'] and not s['review']
                    and first_screen('P2.2',c['visit']['statement'])['send']):
                s['first_screen']=chosen;return 'review',None,None
            self.deliver(s,chosen)
        elif default=='review' and s['review']:end(s,'withhold','post_review_withhold')
        return default,chosen,None
    def reachable(self,s,h,remaining):
        for m in remaining:
            for d in range(3):
                child=h+((m,d),)
                linear,qs,irt=self.values(s,child)
                pi=expit(linear)
                if pi>=.90:continue
                # A later willing agent or current abstainer eligible for forcing.
                if gain(pi,max(max(qs.values(),default=0.),irt[m]))>=0:return True
                if self.reachable(s,child,tuple(x for x in remaining if x!=m)):return True
        return False
    @staticmethod
    def deliver(s,m):
        c=s['candidates'][m];s.update(answer=c['visit']['statement']['answer'],picked=m,origin=c['origin'])
        end(s,'answer','deliver_'+c['origin'])
    def apply_review(self,s,r):
        s['review']=r
        s['last_action']='review'
        if r['transport_status']!='ok' or (r['category']=='UNCLEAR' and r['comparison_failures']):
            end(s,'technical','review_technical');return
        cat=r['category'];stats=self.reviewers['by_reviewer'][str(r['model'])]
        s['review_lr']=math.log(stats['lr'][cat])
        if 'first_screen' in s:
            who=s['first_screen']
            if cat=='SUPPORT' and who in r['matched']:self.deliver(s,who)
            else:end(s,'withhold','first_review_'+cat)
            return
        if cat in ('SUPPORT','NEW'):
            if cat=='SUPPORT':
                who=r['matched'][0];c=s['candidates'][who]
            else:
                who=r['model'];v=dict(id=r['id'],model=who,statement=dict(action='TAKE',answer=r['answer'],evidence=r['overall_steps'],chain=''))
                c=dict(visit=v,weak=features(v['statement'],s['question'])[1])
            c.update(fixed=stats['correctness'][cat],delta=0.,origin=cat)
            s['candidates']={who:c}
        else:
            for who in r['veto']:s['candidates'].pop(who,None)


def review_visits(s):
    # Retain observed abstentions and expose each currently active candidate once.
    visits=[v for v in s['visits'] if v['statement']['action']=='ABSTAIN' or
            (s['candidates'].get(v['model'],{}).get('visit',{}).get('id')==v['id'])]
    ids={v['id'] for v in visits}
    visits.extend(c['visit'] for c in s['candidates'].values() if c['visit']['id'] not in ids)
    return visits

