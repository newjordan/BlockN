"""python -m scripts.shizuoka_cha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shizuoka_cha import START, members, height
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shoe':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Tea harvest shuttle'
        step = np.arange(177)
        clock = accessor(step[:,None]/4,'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,start) in enumerate(zip(groups,START,strict=True)):
            x = 44-abs((step+start+44)%176-88)
            delta = [[v-start,height(v)-height(start),0] for v in x]
            children = [ids[n] for n in group]
            moved.update(children)
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=accessor(delta,'VEC3'),interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tea='80ab37',hedge='528431',earth='796640',mast='b33716',saddle='ffac32',
                  kusabi='00cabe',red='bb3520',cable='334345',gold='ffc849')
    path = OUT/'shizuoka_cha.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.58,.49,-1],[0,16,0],128,None),
             ('interior',[.39,.32,-1],[0,14,2],15,(2,-2)),
             ('section',[0,0,-1],[0,21,0],108,(2,-18)),
             ('joinery',[1,.54,-.64],[-48,19,-18],8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)&(z<10)&(y<18)&~np.isin(roles,['kawara','earth'])
        if i==2:
            return (z<=-15)|(roles=='earth')|((roles=='board')&(abs(x)<45)&(z<-14))
        if i==3:
            keep = (x<-46)&(z<-14)&np.isin(roles,['mast','saddle','kusabi','cable'])
            tri[roles=='mast'] += [-1,0,0]
            tri[roles=='kusabi'] += [1.65,0,0]
            tri[roles=='cable'] += [0,.75,0]
            return keep
        return y>-2
    compare('shizuoka_cha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
