"""python -m scripts.nagoya_rei_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_rei import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(jade='00796b',indigo='24397d',rouge='dc2432',gilt='ffbf22',ink='181626',
                  face='ffebc8',hand='ffd492',fork='e39445',wrist='be3325',peg='41221c',
                  capnut='ffba24',bamboo='f7d264',yard='baa890',sleeve='30459b',hemp='ffdf98',
                  lantern='ff8533',silk='fff6db',feather='d42539',shaft='572919')
    COLORS.update(stile="b54122",link="ffbc69",gold="ffbd25",boss="ffc233",pin="362017",lacquer="19152b",china="fffad8",tea="88ae32",silk="ca2447",robe="20377e",water="469297")
    export(path,members)

    def populate(doc,nodes,ids,anim,accessor):
        t = np.arange(601)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        tracks = list(groups(t))
        counts = [sum(1 for _ in stock()) for *_,stock in tracks]
        start = len(ids)-sum(counts)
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
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'nagoya_rei.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.37,-1],[18,12,-10],141,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.26,.21,-1],[19,4,-26],10,None),
             ('joinery',[.52,.45,-1],[19.3,4.5,-27.4],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-18)<4.5)&(z<-21)&(z>-28)
        if i==3:
            keep = (abs(x-18)<4)&(z<-27)&(z>-28)&np.isin(roles,['stile','pin','boss','link'])
            tri[keep&(roles=='link'),:,2] -= .42
            tri[keep&(roles=='boss')&(z<-27.58),:,2] -= .7
            return keep
        return np.ones(len(x),bool)
    compare('nagoya_rei',tri,rgb,views,filters)


if __name__=='__main__':
    main()
