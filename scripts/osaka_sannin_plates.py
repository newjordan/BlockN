"""python -m scripts.osaka_sannin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_sannin import members, pivots, stroke
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='control':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sannin'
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
    COLORS.update(stile='b03729',summer='de9756',tusk='ffca38',gold='ffba26',ink='211b31',
                  jade='168578',violet='735297',scarlet='de352b',mask='fff3de',night='192749',
                  seat='a8342e',mat='dabb85',court='baa994',pillar='a53720',plate='16797a')
    path = OUT/'osaka_sannin.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.67,.55,-1],[0,10,-5],110,None),
             ('interior',[.16,.17,-1],[0,6,6],18,None),
             ('section',[1,0,0],[0,14,-5],51,None),
             ('joinery',[.78,.45,-1],[3,12.4,2.3],4.8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (z>0)&(y<15)&(abs(x)<15)
        if i==2:
            return (abs(x)<29)&(x<=.01) | np.isin(roles,["court","dais"])
        if i==3:
            keep = (abs(x-3)<1)&(z<7)&np.isin(roles,['stile','summer','tusk'])
            tri[roles=='tusk'] += [1.15,0,0]
            tri[roles=='stile'] += [0,0,-1.68]
            return keep
        return y>-1
    compare('osaka_sannin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
