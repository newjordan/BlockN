"""python -m scripts.sendai_sasakaze_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_sasakaze import members, tier, SITES, DROP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"gold":[.8,.4,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Milky Way'
        t = np.linspace(0,10,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        sizes = [len(list(tier(0,k))) for k in range(3)]
        start = len(ids)-len(SITES)*sum(sizes)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        def group(count,pivot,offset,angle,extra):
            nonlocal start
            children = [ids[i] for i in range(start,start+count)]
            start += count
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            idx = len(nodes)
            nodes.append(dict(children=children+extra,translation=list(offset),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            return idx
        for j,p in enumerate(SITES):
            last = 0
            for k,count in enumerate(sizes):
                angle = (.29+.14*k)*np.sin(t*np.pi/2.5+j*np.pi/5-k*np.pi/3)
                child = [len(nodes)+1] if k<2 else []
                idx = group(count,p+k*DROP,DROP if k else p,angle-last,child)
                if not k:
                    roots.append(idx)
                last = angle
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='ac9587',vermilion='ac2614',bronze='233046',gold='ffcc39',
                  bamboo='b1ac54',reed='668542',node='edd679',paper='fffbe8',keeper='00a998',
                  hanger='fa4d24',pillow='942419',drive='eda64d',coral='ff2959',aqua='28cafa',
                  violet='8845ce',jade='04b990',saffron='ff891d')
    path = OUT/'sendai_sasakaze.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.18,.44,-1],[20,11,-7],137,None),
             ('interior',[.5,.92,-1],[32,9,0],27,(2,-3.6)),
             ('section',[-1,.04,0],[20,14,-11],77,(0,20)),
             ('joinery',[.83,.48,-1],[24.7,15,-41],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-20)&(y<14.18)&~np.isin(roles,["plaster","kawara","taruki","renji","fascia","sill","cap","gable","barge"])
        if i==3:
            keep = (x>21)&(x<25)&(z<-38)&np.isin(roles,['drive','hanger','keeper','pillow'])
            for role,d in [('keeper',1.6),('pillow',.86),('hanger',.2)]:
                tri[keep&(roles==role),:,0] += d
            tri[keep&(roles=="pillow"),:,1] += 1.13
            return keep
        return np.ones(len(x),bool)
    compare('sendai_sasakaze',tri,rgb,views,filters)


if __name__=='__main__':
    main()
