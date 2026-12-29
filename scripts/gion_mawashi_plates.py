"""python -m scripts.gion_mawashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gion_mawashi import members, SITES, turns
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(scarlet='cc2532',indigo='20478b',jade='078878',purple='842268',flame='eb521a',
                  street='505565',bamboo='c5ae71',gilt='ffbb2d',silk='fff1d2',lantern='ff9433',
                  hub='bb5623',spoke='bd833c',felloe='372334',runner='dc7937',axle='743e27',drawkey='ffcf28')
    export(path,members,emission={'lantern':[1,.32,.02]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.arange(601)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        starts = [i for i in range(len(ids)) if '.runner.' in nodes[ids[i]]['name']][::2]
        assert len(starts)==len(SITES)
        moving = {ids[i] for i in range(starts[0],len(ids))}
        roots[:] = [i for i in roots if i not in moving]
        for i,(pos,start,end) in enumerate(zip(SITES,starts,starts[1:]+[len(ids)])):
            kids = [ids[k] for k in range(start,end)]
            for k in kids:
                mat = nodes[k]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pos).tolist()
            half = turns(t,i)/2
            q = np.column_stack((0*t,np.sin(half),0*t,np.cos(half)))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=kids,translation=pos,rotation=[0,0,0,1]))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'gion_mawashi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.44,-1],[0,10,-2],78,None),
             ('interior',[.65,.38,-1],[0,6,-2],12,(2,-3)),
             ('section',[1,.35,-.25],[0,1.6,-2],8,(0,0)),
             ('joinery',[.55,.54,-1],[1.16,1.4,-4],2.85,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        local = (abs(x)<4)&(abs(z+2)<5)
        if i==1:
            return local&(y<11)&~np.isin(roles,['jade','silk','kawara'])
        if i==2:
            return local&np.isin(roles,['bamboo','runner','drawkey','axle','hub','felloe','spoke','riser','joist','board'])&(y<3)
        if i==3:
            keep = ((roles=='runner')&(abs(x-1.16)<.3)&(abs(z+2)<3.1))|((roles=='axle')&(abs(z+4)<.2)&(abs(x)<3))|((roles=='drawkey')&(abs(x-1.16)<.2)&(abs(z+4)<.2))
            tri[keep&(roles=='drawkey'),:,1] += .94
            return keep
        return np.ones(len(x),bool)
    compare('gion_mawashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
