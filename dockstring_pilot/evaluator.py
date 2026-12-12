"""Pilot evaluator: no algorithm imports. Scores/private table never in public."""
import numpy as np
ATTRS=['JAK2','IGF1R','KIT','LCK','MAPK14','MAPKAPK2','MET','PTK2','SRC']
SIGNS=np.array([1]+[-1]*8)

class Session:
    def __init__(self,Y,U,protocol,feedback,budget=60,per_stage=20):
        assert protocol in ('alternating','multistage') and len(Y)>=budget>=8
        self.Y,self.U,self.protocol,self.feedback=Y,U,protocol,feedback
        self.budget,self.per_stage=budget,per_stage
        assert protocol!='multistage' or budget==3*per_stage
        self.evaluated=[];self.queried=[];self.utility_slots=0;self.recs=[];self.done=False
    def rules(self):
        return {'protocol':self.protocol,'property_budget':self.budget,'utility_budget':6 if self.feedback else 0,'recommend_size':3,'stages':3,'evals_per_stage':self.per_stage,'utility_feedback':self.feedback}
    def state(self):
        if self.protocol=='alternating':
            return {'protocol':self.protocol,'done':self.done,'evaluations_used':len(self.evaluated),'evaluations_remaining':self.budget-len(self.evaluated),'utility_used':self.utility_slots,'utility_remaining':(6 if self.feedback else 0)-len(self.queried)}
        stage=min(3,len(self.recs)+1);remaining=stage*self.per_stage-len(self.evaluated)
        return {'protocol':self.protocol,'done':self.done,'stage':stage,'phase':'finished' if self.done else ('evaluate' if remaining>0 else 'recommend'),'stage_evaluations_remaining':remaining,'evaluations_used':len(self.evaluated),'utility_used':self.utility_slots}
    def step(self,a):
        assert not self.done and isinstance(a,dict)
        kind=a.get('type');res={}
        if kind in ('evaluate','utility'):
            assert set(a)=={'type','design'}
            i=a['design'];assert type(i) is int and 0<=i<len(self.Y)
            if kind=='evaluate':
                assert i not in self.evaluated and len(self.evaluated)<self.budget
                if self.protocol=='multistage':assert self.state()['phase']=='evaluate'
                self.evaluated.append(i);res={'design':i,'y':dict(zip(ATTRS,(self.Y[i]*SIGNS).tolist()))}
            else:
                assert self.protocol=='alternating' and self.feedback and i in self.evaluated and i not in self.queried and len(self.queried)<6
                self.queried.append(i);self.utility_slots+=1;res={'design':i,'utility':float(self.U[i])}
        elif kind=='recommend':
            assert set(a)=={'type','designs'}
            ids=a['designs'];assert type(ids) is list and len(ids)==3 and len(set(ids))==3 and all(type(i) is int and i in self.evaluated for i in ids)
            if self.protocol=='multistage':assert self.state()['phase']=='recommend'
            self.recs.append(ids);res={'designs':ids}
            if self.protocol=='alternating' or len(self.recs)==3:self.done=True;res['episode_finished']=True
            elif self.feedback:
                res['utilities']=[{'design':i,'utility':float(self.U[i])} for i in ids];self.utility_slots+=len(ids);self.queried.extend(i for i in ids if i not in self.queried)
        else:raise ValueError('illegal action')
        return {'accepted':True,'error':None,'result':res,'state':self.state()}
    def scores(self):
        assert self.done
        best=float(self.U[self.evaluated].max());chosen=float(self.U[self.recs[-1]].max());star=float(self.U.max())
        return {'regret':star-chosen,'search_loss':star-best,'selection_loss':best-chosen,'m1_regret':star-float(self.U[self.recs[-1][0]]),'best_evaluated_u':best,'recommended_u':chosen,'u_star':star}

def public(X,session):
    return {'schema':'dockstring-pilot-public/1','feature_matrix':X,'design_ids':list(range(len(X))),'properties':[{'name':n,'direction':'minimize'} for n in ATTRS],'rules':session.rules(),'feature_description':'Public Morgan256 radius2 fingerprints L2normalized. Values are oriented costs; JAK2 raw, other eight negated.'}
