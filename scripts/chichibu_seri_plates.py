"""python -m scripts.chichibu_seri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_seri import members, groups, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(scarlet='e83020',indigo='20295e',jade='008579',ink='211932',gilt='ffc22b',
                  silk='ffefdb',face='fff2ec',lantern='ffad38',street='49445e',kawara='273c58',
                  way='763b31',shuttle='da742f',tongue='fcd06d',pillar='ae3017',rack='803721')
    export(path,members,emission={'lantern':[1.,.34,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Curtain call'
        t = np.linspace(0,10,601)
        clock = accessor(t[:,None],'SCALAR')
        counts = [len(list(g)) for g in groups(0)]
        start = len(ids)-sum(counts)*len(SITES)
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for i in range(len(SITES)):
            beat = 1+np.cos(t*np.pi/5+(i-4)*2*np.pi/9)
            def ease(v):
                return .5-.5*np.cos(np.pi*np.clip(v,0,1))
            split = 2.8*ease(beat/.45)
            run = 3.4*ease((beat-.5)/1.4)
            zero = t*0
            for n,d in zip(counts,[(-split,zero,zero),(split,zero,zero),(zero,zero,-run),(zero,zero,-2*run)]):
                children = [ids[j] for j in range(start,start+n)]
                start += n
                a = np.column_stack(d)
                idx = len(nodes)
                roots.append(idx)
                nodes.append(dict(children=children,translation=a[0].tolist()))
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='translation')))
                anim['samplers'].append(dict(input=clock,output=accessor(a,'VEC3'),interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'chichibu_seri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.41,-1],[20,11,-12],137,None),
             ('interior',[.48,.32,-1],[20,8,-42],16,(2,-49)),
             ('section',[-1,.03,0],[20,16,-40],37,(0,19.99)),
             ('joinery',[.29,.26,-1],[20.75,4.8,-49],3.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<6)&(z<-25)&(roles!='street')
        if i==1:
            return center&(y<11)&~((x>22.6)&(z>-42))
        if i==2:
            return center
        if i==3:
            keep = center&(abs(x-20.75)<.36)&np.isin(roles,['way','shuttle','tongue'])
            for j,r in enumerate(['way','shuttle','tongue']):
                tri[keep&(roles==r)] += [0,.32*(j-1),3.1*(j-2)]
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_seri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
