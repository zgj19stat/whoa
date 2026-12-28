"""Apply the recorded delivery and equivalence grades to terminal actions."""


def score(bank,states,keys,tag):
    cases=[]
    for s in states:
        if s['terminal']=='answer' and s.get('answer'):
            k=keys[s['record_id']]
            cases.append(dict(k,request_id=s['record_id'],answer_status='TAKE',answer=s['answer']))
    out,_=bank.grade(cases,tag)
    grades={r['request_id']:r for r in out}
    for s in states:
        r=grades.get(s['record_id'])
        if r:
            d=r['delivery']
            final=('technical' if d is None or (d=='candidate' and r['side']=='A' and r['correct'] is None)
                   else 'answer' if d=='candidate' else 'no_candidate')
            s.update(terminal=final,correct=r['correct'],grading={k:v for k,v in r.items()
                     if k in ('delivery','equivalence','delivery_judge_id','equivalence_judge_id','em')})
        else:
            s['correct']=False if s['side']=='A' and s['terminal']!='technical' else None
