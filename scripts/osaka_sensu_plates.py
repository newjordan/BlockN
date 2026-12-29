"""python -m scripts.osaka_sensu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_sensu import members, STAGES, HEIGHT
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
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Three sunrises'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            x = STAGES[i//15]
            ray = i%15-7
            # Outer stages bow twice while the central sun bows once.
            phase = np.radians(-4.5*ray)*(1-np.cos(t*np.pi/12*(2 if x else 1)))
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-x,-HEIGHT,0]))
            parent = dict(name=f'ray{i}',children=[len(nodes)-1],translation=[x,HEIGHT,0])
            target = 'rotation'
            out = accessor(np.column_stack([zero,zero,np.sin(phase/2),np.cos(phase/2)]),'VEC4')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='205167',gold='ffcd43',sun='d22d19',silk='ffebc1',coral='f06036',
                  eye='166469',socket='ad4424',rib='db9134',key='ffc642',lamp='ffbc47',
                  cushion='cd3825',bench='d38135',washer='48353a',cheek='922512')
    path = OUT/'osaka_sensu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.45,-1],[0,9,9],114,None),
             ('interior',[.52,.34,-1],[0,4,18],24,None),
             ('section',[-1,.03,.01],[0,11,12],50,None),
             ('joinery',[.72,.46,-1],[0,3.5,0],3.75,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<14)&(z>10)&(z<31)&(y<7)&(y>0)
        if i==2:
            return (abs(x)<2.3)&(roles!='river')
        if i==3:
            keep = (abs(z)<.101)&(abs(x)<1)&np.isin(roles,['eye','socket','rib','key'])&(np.abs(tri[:,:,2]).max(1)<.101)
            tri[roles=='key'] += [.78,0,0]
            tri[roles=='eye'] -= [0,.15,0]
            tri[:,:,1][roles=="rib"] = np.minimum(tri[:,:,1][roles=="rib"],4.26)
            tri[roles=='rib'] += [0,.61,0]
            return keep
        return np.ones(len(x),bool)
    compare('osaka_sensu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
