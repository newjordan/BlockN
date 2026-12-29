"""python -m scripts.inuyama_kiso_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inuyama_kiso import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='balancepin':
                p = m.bounds.mean(0)
                start = i
            if role=='toe':
                groups.append((start,i+1,p))
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Kiso drawstairs'
        t = np.linspace(0,8,129)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,p in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            a = (-np.pi/4)*np.sin(np.pi*np.clip((t-1)/6,0,1))**2
            q = np.zeros((len(t),4))
            q[:,0] = np.sin(a)
            q[:,3] = np.cos(a)
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'drawstairs')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='316987',housing='a86033',liner='61291c',drive='ffc942',returnkey='b62818',
                  iron='414751',step='e3aa62',plank='c08248',rail='c73616',balancepin='e79549',
                  bluff0='625e49',bluff1='776b56',bluff2='596148',bluff3='766345')
    path = OUT/'inuyama_kiso.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.72,.36,1],[0,1,24],112,None),
             ('interior',[-.55,.62,1],[-19,-24,59],17,None),
             ('section',[1,.09,.03],[0,1,23],103,None),
             ('joinery',[1,.51,.63],[-19,-24.6,60],3.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return ((x<-11)|(r=='pontoon'))&(z>48)&(y<-20.9)&(r!='kawara')
        if i==2:
            return (x<0)&~np.isin(r,['river','pontoon'])
        if i==3:
            keep = (x>-19.4)&np.isin(r,['housing','liner','drive','returnkey','balancepin'])
            tri[r=='liner'] += [.73,0,0]
            tri[r=='drive'] += [.8,.32,0]
            tri[r=='returnkey'] += [.85,.61,0]
            tri[r=='balancepin'] -= [.55,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('inuyama_kiso',tri,rgb,views,filters)


if __name__=='__main__':
    main()
