"""python -m scripts.takamatsu_mio_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takamatsu_mio import STATIONS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('start','sea'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.41,.04],'coral':[1,.08,.01]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Double tide'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==1+len(STATIONS)
        for i,group in enumerate(groups):
            children = [ids[n] for n in group]
            moved.update(children)
            roots.append(len(nodes))
            dy = 2*np.sin(np.pi*t/12)
            out = accessor(np.column_stack([0*t,dy,0*t]),'VEC3')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(children=children))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pile='bd4125',guide='e8ab56',kusabi='008781',sea='418696',start='ffc033',
                  float='ff751e',amber='ffbf40',coral='ff471e',seat='346071',gold='ffb930',red='c7301e',ink='192336')
    path = OUT/'takamatsu_mio.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.32,-1],[0,10,3],119,None),
             ('interior',[.86,.32,-1],[0,7,9],21,(2,5.4)),
             ('section',[.12,.02,-1],[0,10,0],32,(2,0)),
             ('joinery',[.6,.32,-1],[3.25,7.4,0],5.2,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<12)&(z>4.9)&(roles!='sea')&(y<11.5)&(roles!='kawara')
        if i==2:
            return (abs(x)<7)&(z<4)&~np.isin(roles,['sea','kawara','ridge']) | ((roles=='kawara')&(abs(x)<7)&(y>16))
        if i==3:
            keep = (abs(x)<5)&np.isin(roles,['pile','guide','kusabi'])
            tri[roles=='pile'] += [1.55,0,0]
            tri[roles=='guide'] -= [.5,0,0]
            tri[roles=='kusabi'] -= [0,0,1.55]
            return keep
        return y>-7
    compare('takamatsu_mio',tri,rgb,views,filters)


if __name__=='__main__':
    main()
