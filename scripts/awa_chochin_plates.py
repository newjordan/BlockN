"""python -m scripts.awa_chochin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_chochin import members, pivots, stroke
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
    export(path,stream,emission=dict(paper=[.82,.44,.15],poppy=[.7,.04,.01]))

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Awa'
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
    COLORS.update(collar='c86932',spindle='ffce72',low='178c90',high='b82716',journal='584537',
                  paper='ffedac',poppy='fb401c',indigo='183862',court='473b4e',gilt='ffbd28',
                  rail='e43619',hashira='af301c',shoe='e19335',lid='d98b34',rib='782b1a',plate='259185')
    path = OUT/'awa_chochin.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.32,-1],[0,22,0],66,None),
             ('interior',[.65,.52,-1],[0,3.45,0],12,(2,-1.4)),
             ('section',[0,0,-1],[0,24,0],59,(2,0)),
             ('joinery',[.68,.64,-1],[0,.74,0],4.1,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)&(y<7.7)&(y>-.31)&~np.isin(roles,["kawara","taruki","fascia","beam","nuki","kusabi"])
        if i==3:
            keep = (abs(x)<2)&(y<4)&np.isin(roles,['collar','low','high','spindle'])
            tri[roles=='low'] += [1.18,0,0]
            tri[roles=='high'] -= [0,0,1.18]
            tri[roles=='spindle'] += [0,1,0]
            return keep
        return y>-1
    compare('awa_chochin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
