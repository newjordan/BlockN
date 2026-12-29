"""python -m scripts.kanazawa_kasaage_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_kasaage import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(pond='367a91',pine='155843',snow='e9fbff',stave='aa4723',tail='f2ab43',
                  gold='fbc145',scarlet='e82811',silk='b51626',paper='ffeac4',straw='f6ca77',
                  spar='bc6524',strut='e8ad64',pin='fbd131')
    export(path,members,emission={'paper':[1,.52,.12]})

    def populate(doc,nodes,ids,anim,accessor):
        t = np.arange(601)/60
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        tracks = list(groups(t))
        counts = [sum(1 for _ in stock()) for *_,stock in tracks]
        start = len(ids)-sum(counts)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for (pos,axis,a,_),n in zip(tracks,counts):
            kids = [ids[k] for k in range(start,start+n)]
            start += n
            for k in kids:
                mat = nodes[k]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pos[0]).tolist()
            def channel(path,data,kind):
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=path)))
                anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
            if np.any(pos!=pos[0]):
                channel('translation',pos,'VEC3')
            if a is not None:
                half = (a-a[0])/2
                channel('rotation',np.column_stack((np.sin(half[:,None])*axis,np.cos(half))),'VEC4')
            roots.append(len(nodes))
            nodes.append(dict(children=kids,translation=pos[0].tolist(),rotation=[0,0,0,1]))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'kanazawa_kasaage.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.37,-1],[20,12,-9],154,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[-1,.05,0],[20,12,-6],115,(0,0)),
             ('joinery',[1,.38,-.6],[20,19,-22],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==3:
            keep = (abs(x-20)<2)&(abs(z+22)<2)&(abs(y-19)<1)&np.isin(roles,['stave','tail'])
            tri[keep&(roles=='tail'),:,1] += .83
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_kasaage',tri,rgb,views,filters)


if __name__=='__main__':
    main()
