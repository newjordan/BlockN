"""python -m scripts.lofoten_fleet_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten_fleet import members, roll, STEP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role=='sector' and start is None:
                start = i
                pivot = m.bounds.mean(0)
                pivot += [1.6,1.5,0]
            if role=='way' and start is not None:
                groups.append((start,i,pivot))
                start = None
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Launch'
        t = np.linspace(0,8,257)
        a = 10*STEP*np.sin(np.pi*t/4)
        dy,dz = roll(a)
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spin = accessor(np.column_stack([np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,pivot in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            drift = accessor(np.column_stack([zero,dy,dz])+pivot,'VEC3')
            for target,out in [('rotation',spin),('translation',drift)]:
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='STEP'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'launch cradles')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sector='ae4823',peg='ffc321',bearer='197776',way='532616',bolster='ba5721',
                  amber='ffbe53',gilt='ffb628',clinker='b54719',larch='ec8d43',carving='db5023',
                  mast='88321d',tar='253240',slate='465667',dragon='ad3019',gold='fabc29')
    path = OUT/'lofoten_fleet.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.48,-1],[0,15,0],162,None),
             ('interior',[1,.41,-.62],[0,4,0],22,None),
             ('section',[.04,.02,-1],[0,20,0],46,None),
             ('joinery',[1,.57,-.38],[1.6,3.35,0],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x<5)&(x>-7)&(z>-10)&(z<10)&(y<13)&~np.isin(roles,["tar","slate","rib","mast","knee","aisle_tie","girt"])
        if i==2:
            return (abs(x)<14)&(z>-3)&(z<4)
        if i==3:
            keep = (x>0)&np.isin(roles,['sector','peg','bearer','way'])&(abs(z)<8)
            tri[roles=='peg'] += [1.5,.3,0]
            tri[roles=='bearer'] += [0,1.15,0]
            return keep
        return np.ones(len(x),bool)
    compare('lofoten_fleet',tri,rgb,views,filters)


if __name__=='__main__':
    main()
