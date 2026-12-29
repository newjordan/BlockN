"""python -m scripts.tsugaru_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tsugaru_ogi import members, pivots, stroke
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='arbor':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission=dict(paper=[.82,.44,.15],sun=[.7,.04,.01]))

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Neputa'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,(_,pivot,axis)) in enumerate(zip(groups,pivots(),strict=True)):
            angle = stroke(time,i)
            q = np.column_stack([np.outer(np.sin(angle/2),axis),np.cos(angle/2)])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            out = accessor(q,'VEC4')
            kind = 'rotation'
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sole="208477",standard="d77430",peg="ffd32a",bearing="782514",arbor="bb6728",journal="422627",
                  sun="ff3919",paper="fff4cb",sea="137ca4",foam="98e4eb",gold="ffb623",indigo="192652",court="433c53")
    path = OUT/'tsugaru_ogi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.42,-1],[0,7,2],88,None),
             ('interior',[.55,.28,-1],[0,7,-20],20,None),
             ('section',[0,0,-1],[0,11,1],72,(2,2)),
             ('joinery',[.68,.52,-1],[0,3,-22],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<10)&(abs(z+20)<4)&~((z<-20)&np.isin(roles,['paper','sun','gold','sea','foam','indigo']))
        if i==3:
            keep = (abs(x)<2)&(abs(z+22)<1)&np.isin(roles,['sole','standard','peg'])
            tri[roles=='peg'] -= [0,0,1.2]
            tri[roles=='standard'] += [0,1,0]
            return keep
        return y>-1
    compare('tsugaru_ogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
