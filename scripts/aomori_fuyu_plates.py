"""python -m scripts.aomori_fuyu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_fuyu import members, PIVOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='eye':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Snow echo'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,g in enumerate(groups):
            i,j = divmod(k,2)
            p,axis = list(PIVOTS[k]),[1,0,0]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'bachi-{i}-{j}',translation=p,children=[len(nodes)-1]))
            phase = np.pi*(t-i/6-j)
            half = (2*j-1)*np.deg2rad(19)*(1-np.cos(phase))/2
            out = accessor(np.column_stack([np.sin(half)[:,None]*axis,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='dcecf5',shaft='334564',tusk='ffae21',cheek='c44321',eye='864520',
                  hide='ffe3a2',felt='fa4437',bush='508895',gold='ffbb11',red='bb3321',lamp='ff7026',
                  wrap='ffe540',lacquer='8c231d',kawara='96acbf')
    path = OUT/'aomori_fuyu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.48,-1],[0,8,0],133,None),
             ('interior',[.48,.36,-1],[0,7,0],24,None),
             ('section',[1,.04,.03],[0,12,0],41,None),
             ('joinery',[.68,.57,-1],[0,11.6,-2.9],5.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<12)&(abs(z)<10)&(y<15.4)
        if i==2:
            return (abs(x)<4)&(roles!='snow')
        if i==3:
            keep = (abs(x)<2)&(z<0)&np.isin(roles,['shaft','cheek','tusk','eye','bush','arm'])
            tri[roles=='tusk'] += [0,1.25,0]
            tri[roles=='cheek'] += np.sign(x[roles=='cheek'])[:,None,None]*[1,0,0]
            tri[roles=='shaft'] += [-1.2,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('aomori_fuyu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
