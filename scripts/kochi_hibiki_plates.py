"""python -m scripts.kochi_hibiki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kochi_hibiki import members, pivots, stroke
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='hub':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Hibiki'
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
    COLORS.update(cap="207c86",head="da7833",drift="ffda40",ink="212438",red="fb3312",gold="ffbc15",shoe="392020",soundboard="ee7935",hub="ffd878",court="525468",pillar="ab3015")
    path = OUT/'kochi_hibiki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.78,.52,-1],[0,13,10],104,None),
             ('interior',[.44,.28,-1],[0,10,-30],34,None),
             ('section',[0,0,-1],[0,10,-30],32,(2,-30)),
             ('joinery',[.67,.5,-1],[10,12.4,-32],5.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(z+30)<6)&(y<15.22)&~np.isin(roles,["taruki","fascia","kawara"])&~((z<-31)&(y>11.9))
        if i==2:
            return abs(z+30)<6
        if i==3:
            keep = (abs(x-10)<1.5)&(abs(z+32)<1.1)&np.isin(roles,['head','cap','drift'])
            tri[roles=='drift'] -= [0,0,1.75]
            tri[roles=='cap'] += [0,1.5,0]
            return keep
        return y>-1
    compare('kochi_hibiki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
