"""python -m scripts.suwa_akari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suwa_akari import LANES, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='keel':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.41,.04],'coral':[1,.08,.01]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Across the mirror'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(LANES)
        for i,group in enumerate(groups):
            children = [ids[n] for n in group]
            moved.update(children)
            roots.append(len(nodes))
            dz = (-1)**i*36*(np.cos(t*np.pi/24)-1)
            out = accessor(np.column_stack([0*t,0*t,dz]),'VEC3')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(children=children))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rise='c15b28',fall='e9ad59',drift='008781',amber='ffbf40',coral='ff471e',
                  pier='854023',ice='94c7d6',seat='346071',gold='ffb930',red='c7301e',ink='192336')
    path = OUT/'suwa_akari.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.65,-1],[0,7,0],145,None),
             ('interior',[-1,.17,-.28],[4,16,0],18,(0,-1)),
             ('section',[-1,.015,-.005],[0,13,0],32,(0,-1)),
             ('joinery',[.66,.17,-1],[0,5,0],4.4,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(z)<6)&(y>10)
        if i==2:
            return (abs(z)<12)&(y>0)
        if i==3:
            keep = (abs(z)<5)&(abs(x)<1)&np.isin(roles,['rise','fall','drift'])
            tri[roles=='rise'] -= [.85,0,0]
            tri[roles=='fall'] += [.55,0,0]
            tri[roles=='drift'] += [2.2,0,0]
            return keep
        return y>-3
    compare('suwa_akari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
