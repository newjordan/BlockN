"""python -m scripts.osaka_dojima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_dojima import members, flip, CENTERS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='drum':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Dojima'
        time = np.linspace(0,10,241)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(CENTERS)
        for j,group in enumerate(groups):
            a = flip(j,time)
            p = np.array([CENTERS[j],5.5,0])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            zero = np.zeros_like(a)
            out = accessor(np.column_stack([np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4')
            kind = 'rotation'
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(canal='308592',quay='c8aa84',drum='d27028',drawpin='ffb61a',arbor='af321d',
                  cheekpost='ad6531',liner='287c82',foil='ffda65',indigo='182946',red='a42921',
                  rim='de8823',bale='d29e41',rope='53291a',mat='dec893',pile='47261e')
    path = OUT/'osaka_dojima.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.47,-1],[0,8,17],136,None),
             ('interior',[-.48,.53,-1],[11,8,13],28,(2,9)),
             ('section',[.1,.14,-1],[11,4,0],21,(2,0)),
             ('joinery',[.74,.52,-1],[13.25,5.65,0],4.4,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-11)<10)&(abs(z-13)<6)&(y<17)&(roles!='kawara')
        if i==2:
            return (abs(x-11)<9)&(abs(z)<2.9)&(roles!='canal')
        if i==3:
            keep = (abs(x-11)<3)&(abs(z)<1)&np.isin(roles,['cheekpost','drawpin','arbor','liner','drum'])
            for r,d in [('drawpin',[0,1.5,0]),('cheekpost',[.45,0,0]),('liner',[-.55,0,0]),('drum',[-1.14,0,0])]:
                tri[keep&(roles==r)] += d
            return keep
        return y>-4
    compare('osaka_dojima',tri,rgb,views,filters)


if __name__=='__main__':
    main()
