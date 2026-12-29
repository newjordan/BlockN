"""python -m scripts.matsuyama_toki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsuyama_toki import STATIONS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='start':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.41,.04],'coral':[1,.08,.01]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Noon relay'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(STATIONS)
        for i,group in enumerate(groups):
            children = [ids[n] for n in group]
            moved.update(children)
            roots.append(len(nodes))
            # Fast drop, hold, slow recovery
            phase = t-3*i
            down = np.clip(phase/2,0,1)
            up = np.clip((phase-8)/24,0,1)
            dy = 5*(np.cos(np.pi*down)-np.cos(np.pi*up))
            out = accessor(np.column_stack([0*t,dy,0*t]),'VEC3')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(children=children))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='c15b28',topmast='e9ad59',start='ffb930',drift='008781',amber='ffbf40',coral='ff471e',
                  pier='854023',ice='94c7d6',seat='346071',gold='ffb930',red='c7301e',ink='192336')
    path = OUT/'matsuyama_toki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.38,-1],[0,23,-4],130,None),
             ('interior',[.58,.17,-1],[0,18,0],18,(2,-1)),
             ('section',[.02,.015,-1],[0,32,0],46,(2,-1)),
             ('joinery',[.57,.25,-1],[0,42,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<11)&(y<24)&(y>=14)&(roles!="ishi")
        if i==2:
            return abs(x)<11
        if i==3:
            keep = (abs(x)<1)&np.isin(roles,['heel','topmast','drift'])
            tri[roles=='heel'] -= [1,.44,0]
            tri[roles=='topmast'] += [.55,.44,0]
            tri[roles=='drift'] += [2.55,0,0]
            return keep
        return y>-3
    compare('matsuyama_toki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
