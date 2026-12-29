"""python -m scripts.kanazawa_chigiri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_chigiri import members, fan, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={'light':[1,.48,.08]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Ripple across the ice'
        t = np.linspace(0,12,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        count = len(list(fan()))
        start = len(ids)-count*len(SITES)
        moved = set()
        for j in range(len(SITES)):
            u = np.clip((6-abs(t-6)-j*.25)/2,0,1)
            dy = 2*(np.cos(np.pi*u)-1)
            for kind,size in [('translation',count-36),('scale',36)]:
                children = [ids[i] for i in range(start,start+size)]
                start += size
                moved.update(children)
                n = len(nodes)
                roots.append(n)
                parent = dict(children=children)
                if kind=='scale':
                    parent['translation'] = [0,5,0]
                    for child in children:
                        nodes[child]['matrix'][13] -= 5
                    values = 1+np.outer(dy/10.63,[0,1,0])
                else:
                    values = np.outer(dy,[0,1,0])
                nodes.append(parent)
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=n,path=kind)))
                anim['samplers'].append(dict(input=clock,output=accessor(values,'VEC3'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='367388',snow='f2faff',pine='126150',jaw='e29a53',stitch='be1536',runner='14877b',
                  rim='b83220',spoke='b83220',light='ffcb43',stay='ffd580',guide='854528',rail='c52823')
    path = OUT/'kanazawa_chigiri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.42,-1],[20,10,-20],143,None),
             ('interior',[.36,.26,-1],[20,10,-58],25,(0,20)),
             ('section',[-1,.02,0],[20,10,-58],24,(0,20)),
             ('joinery',[.55,1,-1],[20,15,-58],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<7)&(abs(z+58)<7)&(roles!='ice')
        if i in (1,2):
            return center
        if i==3:
            keep = center&np.isin(roles,['jaw','stitch','runner'])
            mask = keep&(roles=='jaw')
            a,b,c = tri[mask].transpose(1,0,2)
            side = np.sign(x[mask]-20)
            seam = side==0
            side[seam] = -np.sign(np.cross(b-a,c-a)[seam,0])
            tri[mask,:,0] += .68*side[:,None]
            tri[keep&(roles=='stitch'),:,1] += .76
            tri[keep&(roles=='runner'),:,1] -= .86
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_chigiri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
