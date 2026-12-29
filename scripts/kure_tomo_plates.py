"""python -m scripts.kure_tomo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kure_tomo import members, PIVOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role in ('axle','keel'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Three tides'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,g in enumerate(groups[:6]):
            i,j = divmod(k,2)
            p,axis = list(PIVOTS[k]),[1,0,0]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'leaf-{i}-{j}',translation=p,children=[len(nodes)-1]))
            distance = abs(5*t-55-2*i-p[2])
            half = (1-2*j)*np.deg2rad(45)*np.clip((26-distance)/4,0,1)
            out = accessor(np.column_stack([np.sin(half)[:,None]*axis,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        for i,g in enumerate(groups[6:]):
            children = [ids[n] for n in g]
            moved.update(children)
            roots.append(len(nodes))
            nodes.append(dict(name=f'Flagship-{i}',children=children))
            out = accessor(np.column_stack([0*t,0*t,np.clip(5*t-2*i,0,110)]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes)-1,path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='258499',quay='796958',axle='334564',key='ffb121',eye='b63421',
                  silk='fff6dd',sun='ec3223',race='508895',gold='ffbb11',red='bb3321',lamp='ff7026')
    path = OUT/'kure_tomo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.69,-1],[0,9,-9],121,None),
             ('interior',[.38,.52,-1],[0,10,15],37,None),
             ('section',[0,.04,-1],[0,15,0],99,None),
             ('joinery',[.72,.5,-1],[9.2,13.46,-28],4.5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<15)&(z>0)&(z<31)&(y<21.95)
        if i==2:
            return (abs(z+28)<1.7)&(roles!='water')
        if i==3:
            keep = (x>6)&(x<12)&(z<0)&np.isin(roles,['eye','key','axle','race'])
            tri[roles=='key'] += [0,1.72,0]
            tri[roles=='race'] += [.72,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('kure_tomo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
