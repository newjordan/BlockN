"""python -m scripts.himeji_maki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.himeji_maki import members, GROUPS, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={'light':[1,.35,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Five watches'
        t = np.linspace(0,12,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        counts = [len(list(g())) for g in GROUPS]
        start = len(ids)-sum(counts)*len(SITES)
        moved = set()
        for j,(x,z) in enumerate(SITES):
            u = np.clip((6-abs(t-6)-abs(j-2)*.75)/4,0,1)
            dy = 2.5*(1-np.cos(np.pi*u))
            zero = t*0
            for k,size in enumerate(counts):
                children = [ids[i] for i in range(start,start+size)]
                start += size
                moved.update(children)
                n = len(nodes)
                roots.append(n)
                parent = dict(children=children)
                if k in (0,3,4):
                    parent['translation'] = [x,12,z]
                    for child in children:
                        mat = nodes[child]['matrix']
                        mat[12:15] = (np.array(mat[12:15])-parent['translation']).tolist()
                if k==0:
                    kind = 'rotation'
                    values = np.column_stack((np.sin(dy/2),zero,zero,np.cos(dy/2)))
                elif k<3:
                    kind = 'translation'
                    values = np.outer(dy,[0,1 if k==1 else -1,0])
                else:
                    kind = 'scale'
                    values = 1+np.outer(dy,[0,-1/6 if k==3 else .5,0])
                nodes.append(parent)
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=n,path=kind)))
                anim['samplers'].append(dict(input=clock,output=accessor(values,'VEC4' if not k else 'VEC3'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(moat='234f63',light='ffbb40',pillar='be3020',screen='fff2ca',pale='963522',cross='e49945',
                  stud='ffcf5a',drive='ca3121',barrel='dc9744',wheel='205d62',journal='ffcf50',flange='ae3820',
                  bearing='bf7744',hemp='ffe799',ballast='535768',strap='dba13e',track='a96836')
    path = OUT/'himeji_maki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.28,.46,-1],[20,9,-17],148,None),
             ('interior',[.46,.28,-1],[20,7,-52],22,None),
             ('section',[-1,.02,0],[20,10,-52],23,(0,24.5)),
             ('joinery',[1,.48,-.8],[26,12,-52],7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<10.8)&(abs(z+52)<6)&(roles!='moat')
        if i==1:
            return center&(y<13.4)&(z>-54)
        if i==2:
            return center&~np.isin(roles,['pier','track','bearing'])
        if i==3:
            keep = center&((x>20)|np.isin(roles,['barrel','drive']))&np.isin(roles,['bearing','journal','drive','wheel','barrel','flange'])
            for r,dx in [('barrel',-1),('wheel',-.4),('flange',.25),('bearing',1.6)]:
                tri[keep&(roles==r),:,0] += dx
            return keep
        return np.ones(len(x),bool)
    compare('himeji_maki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
