"""python -m scripts.narita_ren_plates [--reload]"""
import sys
import numpy as np
from core.architecture.narita_ren import members, pivots, stroke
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
        anim['name'] = 'Ren'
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
    COLORS.update(ascent="deb16a",hide="ffedb7",stud="202332",bachi="ffb452",lintel="207c86",fork="da7833",peg="ffda40",hoop="212438",red="fb3312",gold="ffbc15",mallet="392020",cedar="ee7935",hub="ffd878",bank="525468",pillar="ab3015")
    path = OUT/'narita_ren.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.63,-1],[0,24,46],137,None),
             ('interior',[.42,.29,-1],[11,4,0],18,None),
             ('section',[1,0,0],[14,7,0],18,(0,14)),
             ('joinery',[.69,.52,-1],[11,7.6,-2],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(z)<5)&(x>3)&(roles!="bank")&(y<9)&~np.isin(roles,['taruki','fascia','kawara'])
        if i==2:
            return (abs(z)<6)&(x>11.8)
        if i==3:
            keep = (abs(x-11)<1.3)&(abs(z+2)<1)&np.isin(roles,['fork','lintel','peg'])
            tri[roles=='peg'] -= [0,0,1.6]
            tri[roles=='lintel'] += [0,1.3,0]
            return keep
        return y>-2
    compare('narita_ren',tri,rgb,views,filters)


if __name__=='__main__':
    main()
