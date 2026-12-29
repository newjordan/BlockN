"""python -m scripts.gifu_kagari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gifu_kagari import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(water="20506a",strake="c17a43",horn="e68c3b",eye="d13222",key="fab936",pin="26243d",boss="ffbd26",spar="c45c29",band="ffc343",ink="101525",bill="febb32",flame="ffbe17",coal="ff4814",ember="ff7621",hoop="282036",cage="322632",hanger="ba3923")
    export(path,members,emission={"flame":[1,.51,.04],"coal":[1,.08,0]})

    animate_groups(path,groups)


def animate_groups(path,groups):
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
    path = OUT/'gifu_kagari.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-4],141,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.22,.45,-1],[22,1.8,-20],20,None),
             ('joinery',[.55,.35,-1],[25,2.7,-20],2.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-22)<10)&(z<-17)&(z>-24)&(roles!='water')&~((roles=='strake')&(z<-20))
        if i==3:
            keep = (abs(x-25)<2)&(abs(z+20)<1)&(y>1)
            tri[keep&np.isin(roles,['horn','eye'])&(z<-20),:,2] -= .42
            tri[keep&(roles=='key'),:,2] -= .72
            tri[keep&(roles=='boss')&(z<-20),:,2] -= .91
            tri[keep&(roles=='pin'),:,2] -= .58
            return keep
        return np.ones(len(x),bool)
    compare('gifu_kagari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
