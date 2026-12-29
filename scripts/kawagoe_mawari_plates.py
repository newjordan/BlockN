"""python -m scripts.kawagoe_mawari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kawagoe_mawari import fixed, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(roller="ffb532",button="92341b",track="934023",shoe="cd6423",turntable="edbf72",bed="8b4829",king="452232",street="afa08d",jade="008978",beni="be1a16",silk="fff9dd",indigo="174582",gold="ffbe33",lantern="ff9036")
    t = np.arange(601)/60
    tracks = []
    def local():
        yield from fixed()
        for k,p,a,parts in groups(t):
            stock = list(parts)
            tracks.append((k,p,a,len(stock)))
            yield from stock
    export(path,local,emission={'lantern':[1,.26,.01]})

    def populate(doc,nodes,ids,anim,accessor):
        clock = accessor(t[:,None],'SCALAR')
        first = len(ids)-sum(row[-1] for row in tracks)
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for i in range(first,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        parents = {}
        for k,p,a,n in tracks:
            children = [ids[i] for i in range(first,first+n)]
            first += n
            q = np.column_stack([0*t,0*t,0*t,np.cos(a/2)])
            q[:,0 if k=='spin' else 1] = np.sin(a/2)
            dest = roots if k in ('stage','orbit') else parents['orbit' if k=='yaw' else 'yaw']
            dest.append(len(nodes))
            parents[k] = children
            if k!='yaw':
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(name=f'{k}_{len(nodes)}',children=children,translation=p,rotation=q[0].tolist()))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'kawagoe_mawari.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.3,.49,-1],[20,10,-10],139,None),
             ('interior',[.48,.4,-1],[20,7,-25],11,(2,-25)),
             ('section',[.08,.08,-1],[20,7,-25],16,None),
             ('joinery',[.58,.68,-1],[20,2.9,-25],6.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        local = (abs(x-20)<4)&(abs(z+25)<4)
        if i==1:
            return local&~np.isin(roles,["fascia","kawara","taruki"])&(y<9.35)&(z>-25.1)
        if i==2:
            return local&(z>-25.16)&(z<-22)
        if i==3:
            keep = local&np.isin(roles,['roller','button','king','bed','kusabi','shoe','track','turntable'])
            keep &= (z>-25)|~np.isin(roles,["shoe","turntable"])
            for role,d in [('bed',-.7),('track',-.46),('shoe',.47),('turntable',1),('kusabi',1.45)]:
                tri[keep&(roles==role),:,1] += d
            return keep
        return np.ones(len(x),bool)
    compare('kawagoe_mawari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
