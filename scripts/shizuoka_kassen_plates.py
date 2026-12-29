"""python -m scripts.shizuoka_kassen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shizuoka_kassen import members, pivots, stroke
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
    export(path,stream,emission=dict(paper=[.82,.44,.15],sun=[.7,.04,.01]))

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Tako'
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
    COLORS.update(runner="208477",standard="d77430",drift="ffd32a",bearing="782514",arbor="bb6728",journal="422627",
                  line="ffffbb",bridle="ffcd50",coil="db9241",bow="f79535",spine="882f12",sun="ff3919",paper="fff4cb",sea="137ca4",foam="98e4eb",gold="ffb623",indigo="192652",court="433c53")
    path = OUT/'shizuoka_kassen.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.42,-1],[0,15,0],105,None),
             ('interior',[.5,.23,1],[15,17,-25],11,None),
             ('section',[0,0,-1],[0,20,0],88,(2,14)),
             ('joinery',[.83,.58,-1],[17,1.5,-22],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-15)<5)&(z<-20)&(y>9)&((x<15)|np.isin(roles,['bow','spine','bridle','line']))
        if i==3:
            keep = (abs(x-17)<1)&(abs(z+22)<3)&np.isin(roles,['runner','standard','drift'])
            tri[roles=='drift'] += [1.6,0,0]
            tri[roles=='standard'] += [0,1,0]
            return keep
        return y>-1
    compare('shizuoka_kassen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
