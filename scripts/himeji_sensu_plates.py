"""python -m scripts.himeji_sensu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.himeji_sensu import SITES, LEAVES, members, blade, angle
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(beni='d93020',ink='181746',indigo='373180',mist='2382ab',foam='defaff',
                  aqua='40daca',moon='ffdf70',tooth='bf4920',shank='e9a557',axle='ffd32b',boss='286585')
    export(path,members,emission={'moon':[1,.58,.12]})

    def populate(doc,nodes,ids,anim,accessor):
        t = np.arange(601)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        n = len(list(blade(0)))
        start = len(ids)-len(SITES)*len(LEAVES)*n
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j,p in enumerate(SITES):
            for i in LEAVES:
                kids = [ids[k] for k in range(start,start+n)]
                start += n
                for k in kids:
                    mat = nodes[k]['matrix']
                    mat[12:15] = (np.array(mat[12:15])-p).tolist()
                if i:
                    a = (angle(j,i,t)-angle(j,i,0))/2
                    q = np.column_stack((np.zeros((len(t),2)),np.sin(a),np.cos(a)))
                    anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                    anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
                roots.append(len(nodes))
                nodes.append(dict(children=kids,translation=p,rotation=[0,0,0,1]))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'himeji_sensu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.37,-1],[20,12,-9],139,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[-1,.05,0],[20,12,-6],110,(0,0)),
             ('joinery',[1,.38,-.6],[20,10.4,-21],7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==3:
            keep = (abs(x-20)<4)&(abs(z+21)<2)&np.isin(roles,['sill','shank','tooth','boss','axle'])
            tri[keep&(roles=='shank'),:,1] += .62
            mask = keep&(roles=='boss')
            tri[mask,:,2] += np.sign(z[mask]+21)[:,None]*.68
            return keep
        return np.ones(len(x),bool)
    compare('himeji_sensu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
