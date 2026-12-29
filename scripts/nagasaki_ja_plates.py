"""python -m scripts.nagasaki_ja_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_ja import members, PIVOTS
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
        anim['name'] = 'Chasing the pearl'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        parent = roots
        prev = 0
        for k,g in enumerate(groups):
            p = PIVOTS[k]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            parent.append(len(nodes))
            nodes.append(dict(name=f'vertebra-{k}',translation=[6,0,0] if k else p,children=[len(nodes)-1]))
            parent = nodes[-1]['children']
            angle = .42*np.sin(t*np.pi/24)**2*np.sin(np.pi*(t/2-k/4))
            half = (angle-prev)/2
            prev = angle
            out = accessor(np.column_stack([0*t,0*t,np.sin(half),np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='235776',pin='334564',key='ffae21',jaw='c44321',eye='864520',jade='007955',
                  scale='00bf99',flame='ee3524',pearl='fff6dc',ink='181522',bush='508895',gold='ffbb11',
                  mat='e9c87a',tier='853720',red='bb3321',lamp='ff7026',kawara='3d5066')
    path = OUT/'nagasaki_ja.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.36,-1],[0,15,4],142,None),
             ('interior',[.4,.49,-1],[6,6,5],49,None),
             ('section',[1,.05,.03],[0,19,7],66,None),
             ('joinery',[.55,.5,1],[0,10,-12],5.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<18)&(z<28)&(y<17.9)&(y>=0)
        if i==2:
            return (abs(x)<4)&(roles!='sea')
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['pin','jaw','key','eye','heel','bush'])
            tri[roles=='key'] += [0,1.2,0]
            tri[roles=='jaw'] += np.sign(z[roles=='jaw']+12)[:,None,None]*[0,0,.65]
            tri[roles=='pin'] += [0,0,-1.7]
            tri[roles=='eye'] += [1.36,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('nagasaki_ja',tri,rgb,views,filters)


if __name__=='__main__':
    main()
