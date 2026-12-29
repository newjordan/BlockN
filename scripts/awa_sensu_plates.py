"""python -m scripts.awa_sensu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_sensu import members, STATIONS, LEAVES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='eye':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Awa street wave'
        time = np.linspace(0,16,385)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(STATIONS)*len(LEAVES)
        for i,group in enumerate(groups):
            s,z = STATIONS[i//15]
            j = LEAVES[i%15]
            pivot = np.array([-9.*s,10.07+(j+7)*.16,z])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            theta = j*(.05+.041*np.cos(time*np.pi/8-z*np.pi/50))
            q = np.column_stack([time*0,np.sin(theta),time*0,np.cos(theta)])
            out = accessor(q,'VEC4')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(king='a62f18',arm='e4a251',red='df381c',gold='ffc249',kusabi='00b99e',amber='ffba30',
                  ink='182641',seat='188079',pink='ff8292',silk='fff2d3',rib='b75d21')
    path = OUT/'awa_sensu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.25,2,-.58],[0,5,0],112,None),
             ('interior',[.39,.42,-1],[0,6,11],47,(2,-6)),
             ('section',[0,0,-1],[0,6,0],53,(2,0)),
             ('joinery',[.48,.86,-1],[-9.5,9.6,0],8.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return z<30
        if i==2:
            return abs(z)<3
        if i==3:
            tri[roles=='arm'] += [3.15,0,0]
            tri[roles=='kusabi'] += [-.65,1.2,-.8]
            return (abs(z)<1)&(x<0)&np.isin(roles,['king','arm','kusabi'])
        return y>-2
    compare('awa_sensu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
