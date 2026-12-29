"""python -m scripts.aomori_raijin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_raijin import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(jade='008372',red='e62730',azure='285acd',amber='ffbf22',ink='181626',
                  cream='ffdb99',wire='46251a',sword='dcffff',armour='212045',street='544766',
                  shoe='c97233',eccentric='ef4825',arbor='fbb443',trunnion='53301b',pillow='269083')
    export(path,members,emission={'cream':[.85,.42,.12],'amber':[.8,.35,.02],'red':[.6,.03,.01]})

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
                mat[12:15] = (np.array(mat[12:15])-pos).tolist()
            if a is not None:
                half = (a-a[0])/2
                channel('rotation',np.column_stack((0*t,0*t,np.sin(half),np.cos(half))),'VEC4')
            roots.append(len(nodes))
            nodes.append(dict(children=kids,translation=pos.tolist(),rotation=[0,0,0,1]))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'aomori_raijin.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.17,.37,-1],[20,13,-11],158,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[0,.03,-1],[20,11,-31],19,None),
             ('joinery',[.53,.57,-1],[22,6.6,-31],10,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-20)<7.7)&(z<-27)&(z>-33)
        if i==3:
            keep = (abs(x-22)<4)&(abs(z+31)<3)&np.isin(roles,['arbor','eccentric','shoe','trunnion','pin','pillow'])
            tri[keep&(roles=='shoe'),:,1] += 1
            for role,d in [('eccentric',.65),('pillow',1.5),('trunnion',1.5)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask]+31)[:,None]
            return keep
        return np.ones(len(x),bool)
    compare('aomori_raijin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
