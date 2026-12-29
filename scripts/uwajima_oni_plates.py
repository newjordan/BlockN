"""python -m scripts.uwajima_oni_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uwajima_oni import members, lever, mask, POLL, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"gold":[.8,.4,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Ushi-oni charge'
        t = np.linspace(0,8,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        n,m = len(list(lever())),len(list(mask(0)))
        start = len(ids)-len(SITES)*(n+m)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j,pivot in enumerate(SITES):
            attack = np.sin(np.pi*t/4)**2 * (.5+.5*np.cos(np.pi*(t-j/5)))
            for stage,(count,offset,angle) in enumerate(((n,pivot,-1.08*attack),
                                                        (m,POLL,.86*attack))):
                children = [ids[i] for i in range(start,start+count)]
                start += count
                for i in children:
                    mat = nodes[i]['matrix']
                    center = np.array(pivot) + (POLL if stage else 0)
                    mat[12:15] = (np.array(mat[12:15])-center).tolist()
                q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
                idx = len(nodes)
                nodes.append(dict(children=children,translation=list(offset),rotation=q[0].tolist()))
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
                anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
                if stage:
                    nodes[idx-1]['children'].append(idx)
                else:
                    roots.append(idx)
        anim['extras'] = dict(fps=60)
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='927975',ink='172038',sea='009896',gold='ffbf24',scarlet='e83419',
                  snow='ffffff',paper='ffbd86',violet='743799',wire='38261b',pillow='bb6030',
                  rust='ad4129',root='bd6a35',leader='38bca4',drift='ffae21',axle='ffc87c',sleeve='d23323')
    path = OUT/'uwajima_oni.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.12,.31,-1],[20,12,-12],146,None),
             ('interior',[.5,.92,-1],[32,9,0],27,(2,-3.6)),
             ('section',[-1,.04,0],[20,14,-15],85,(0,20)),
             ('joinery',[.61,.57,-1],[20,10.5,-41],7.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-20)&(y<14.18)&~np.isin(roles,["plaster","kawara","taruki","renji","fascia","sill","cap","gable","barge"])
        if i==3:
            keep = (abs(x-20)<1)&(z<-40)&np.isin(roles,['root','leader','drift'])
            tri[keep&(roles=='root'),:,2] += .9
            tri[keep&(roles=='leader'),:,2] -= .9
            tri[keep&(roles=='drift'),:,0] += 1.45
            return keep
        return np.ones(len(x),bool)
    compare('uwajima_oni',tri,rgb,views,filters)


if __name__=='__main__':
    main()
