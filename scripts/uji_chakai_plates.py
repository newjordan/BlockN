"""python -m scripts.uji_chakai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_chakai import members, pivots
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='runner':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Chakai'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,(pivot,axis)) in enumerate(zip(groups,pivots(),strict=True)):
            angle = 2*np.pi*time*(2+i%3)/8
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
    COLORS.update(river='257681',deck='c88b53',table='eda65e',cotter='ff4919',spindle='117473',
                  runner='555361',bed='928e88',tea='97b833',leaf='89cc61',gold='ffd055',rail='bf3313',
                  hashira='a7371a',plate='175453',grip='df7031',lip='343348',pin='693418')
    path = OUT/'uji_chakai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.67,.47,-1],[0,7,0],103,None),
             ('interior',[1,.47,-.58],[0,5.6,0],11,None),
             ('section',[1,0,0],[0,8,0],55,(0,0)),
             ('joinery',[.82,.43,-1],[2,5.55,-2.5],4.9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x<8)&(x>-20)&(z>-5)&(z<8)&(y<14)
        if i==3:
            keep = (abs(x-2)<1.4)&(abs(z+2.5)<1.4)&np.isin(roles,['leg','table','spindle','cotter','pin','bed'])
            tri[roles=='cotter'] += [-.8,0,-1.32]
            tri[np.isin(roles,['spindle','pin'])] += [0,.94,0]
            tri[roles=='bed'] += [0,1.97,0]
            return keep
        return y>-7
    compare('uji_chakai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
