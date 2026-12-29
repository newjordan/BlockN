"""python -m scripts.gdansk_lina_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gdansk_lina import members, LIFTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('axle','rope','hook'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Lina'
        time = np.linspace(0,16,385)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==3*len(LIFTS)
        for j,group in enumerate(groups):
            i,k = divmod(j,3)
            p = np.array([LIFTS[i],15,0])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            h = 9*np.sin(np.pi*np.clip((time-i)/13,0,1))**2
            zero = np.zeros_like(h)
            values = ([-np.sin(h/2),zero,zero,np.cos(h/2)],
                      [zero+1,1-h/12,zero+1],[zero+p[0],15+h,zero])[k]
            out = accessor(np.column_stack(values),'VEC3' if k else 'VEC4')
            kind = ('rotation','scale','translation')[k]
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='286275',oak='502b1d',tie='663521',slate='295064',clay='ce632e',red='9f3420',
                  gold='ffc153',glass='214151',heel='a44123',lid='ef993b',draw='179597',axle='61301a',
                  spoke='cc5320',rim='78291b',rope='f5b546',crate='e19d51')
    path = OUT/'gdansk_lina.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,.53,1],[0,12,0],131,None),
             ('interior',[1,.48,.63],[12,13,0],22,(0,6.1)),
             ('section',[0,0,1],[12,15,0],38,(2,0)),
             ('joinery',[1,.65,.7],[18,15.5,0],5.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x-12)<6.61)&(y<20)&(y>5)&(abs(z)<6.5)&~np.isin(r,['plaster','red'])
        if i==2:
            return (abs(x-12)<7)&(abs(z)<7)
        if i==3:
            tri[r=='lid'] += [0,1.42,0]
            tri[r=='draw'] += np.sign(z[r=='draw'])[:,None,None]*[1.4,.45,0]
            return (abs(x-18)<1)&np.isin(r,['draw','heel','lid'])
        return y>-3
    compare('gdansk_lina',tri,rgb,views,filters)


if __name__=='__main__':
    main()
