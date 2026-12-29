"""python -m scripts.matsue_hane_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_hane import members, pivots, stroke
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
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Hane'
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
    COLORS.update(lake="377581",capbox="e89b51",bedbox="933827",lakekey="ffd135",landkey="159692",gilt="ffbd23",rail="c13820",plank="ce9055",journal="4d4440")
    path = OUT/"matsue_hane.glb"
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [("exterior",[1,.65,-.65],[0,10,0],111,None),
             ("interior",[.73,.38,1],[0,9,39],19,None),
             ("section",[1,0,0],[0,13,0],103,(0,0)),
             ("joinery",[1,.65,.45],[2.8,7.1,16],3.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (z>31)&(z<43)&(x<6)&(y<11.5)
        if i==3:
            keep = (abs(x-2.8)<.6)&(abs(z-16)<1)&np.isin(roles,["capbox","bedbox","lakekey","landkey","journal"])
            tri[roles=="capbox"] += [0,.93,0]
            tri[roles=="journal"] += [0,.44,0]
            tri[roles=="lakekey"] += [1,.35,0]
            tri[roles=="landkey"] += [1,.35,-.4]
            return keep
        return y>-2
    compare("matsue_hane",tri,rgb,views,filters)


if __name__=='__main__':
    main()
