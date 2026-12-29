"""python -m scripts.nagoya_enso_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_enso import members, groups, SITES, DOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(water='22768a',robe='ae1637',sleeve='183479',face='ffeacf',hair='221929',
                  rouge='e53818',gilt='ffc33c',cypress='e29746',washi='fff4db',sumi='171622',
                  hand='ffe1bc',peg='612519',ferrule='efa333')
    export(path,members)

    def populate(doc,nodes,ids,anim,accessor):
        t = np.arange(601)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        tracks = list(groups(t))
        counts = [sum(1 for _ in stock()) for *_,stock in tracks]
        batch = len(SITES)*2
        start = len(ids)-sum(counts)-batch*DOTS
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]

        def channel(path,data,kind):
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=path)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))

        for (pos,a,_),n in zip(tracks,counts):
            kids = [ids[k] for k in range(start,start+n)]
            start += n
            for k in kids:
                mat = nodes[k]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pos[0]).tolist()
            if np.any(pos!=pos[0]):
                channel('translation',pos,'VEC3')
            if a is not None:
                half = (a-a[0])/2
                channel('rotation',np.column_stack((0*t,0*t,np.sin(half),np.cos(half))),'VEC4')
            roots.append(len(nodes))
            nodes.append(dict(children=kids,translation=pos[0].tolist(),rotation=[0,0,0,1]))
        for i in range(DOTS):
            kids = [ids[k] for k in range(start,start+batch)]
            start += batch
            hidden = (t>0)&(t<10*i/DOTS)
            channel('translation',np.column_stack((0*t,0*t,.07*hidden)),'VEC3')
            roots.append(len(nodes))
            nodes.append(dict(children=kids,translation=[0,0,0]))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'nagoya_enso.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.19,.36,-1],[23,12,0],133,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[0,.03,-1],[20,4,-23],14,None),
             ('joinery',[.46,.63,-1],[22.6,4.9,-23],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (z<-19)&(z>-25)&(abs(x-20)<6)&(y>=-.01)
        if i==3:
            keep = (x>20)&(x<26)&(z<-22.81)&(z>-24)&np.isin(roles,['cypress','rouge','peg','gilt','pivot','handle','ferrule'])&(y>2)&(y<7.3)
            tri[keep&(roles=='rouge'),:,2] -= .55
            tri[keep&(roles=='gilt')&(z<-23.1),:,2] -= 1
            return keep
        return np.ones(len(x),bool)
    compare('nagoya_enso',tri,rgb,views,filters)


if __name__=='__main__':
    main()
