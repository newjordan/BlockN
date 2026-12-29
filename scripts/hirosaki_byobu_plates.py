"""python -m scripts.hirosaki_byobu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki_byobu import members, pivots
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('root','fold'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'flame':[1,.28,.02]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Byobu'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,((k,p,offset),first,second) in enumerate(zip(pivots(),groups[::2],groups[1::2],strict=True)):
            angle = 1.12*np.sin(np.pi*np.clip((time-(i%9)/4)/6,0,1))**2
            parent = len(nodes)
            roots.append(parent)
            for group,origin,translation,a in ((first,p,p,angle),(second,p+offset,offset,-2*angle)):
                children = [ids[n] for n in group]
                moved.update(children)
                for n in children:
                    mat = nodes[n]['matrix']
                    mat[12:15] = (mat[12:15]-origin).tolist()
                q = np.column_stack([0*a,np.sin(a/2),0*a,np.cos(a/2)])
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
                nodes.append(dict(children=children,translation=translation.tolist()))
            nodes[parent]['children'].append(parent+1)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='eef6ff',ice='99cce4',flame='ff921c',shoe='b74c29',pintle='efa35b',lockpin='ffcf30',bronze='25727a',socket='d69226',paper='ffdc91',cedar='ad4525',rail='402120',lattice='612825')
    path = OUT/'hirosaki_byobu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.64,1],[0,7,0],113,None),
             ('interior',[.7,.34,1],[0,2.6,31],14,None),
             ('section',[1,0,0],[0,12,0],86,(0,0)),
             ('joinery',[.58,.65,1],[-2,.78,30],2.45,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (z>29)&(z<34)&(abs(x)<9)&(y<5.4)
        if i==3:
            keep = (abs(x+2)<.4)&(abs(z-30)<.5)&np.isin(roles,['shoe','pintle','lockpin','socket','bronze'])
            tri[roles=='lockpin'] += [0,0,.94]
            tri[roles=='pintle'] += [0,.56,0]
            tri[roles=='bronze'] += [0,.72,0]
            tri[roles=='socket'] += [.55,.25,0]
            return keep
        return (abs(x)<19)&(y>-.19) if i==2 else y>-.19
    compare('hirosaki_byobu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
