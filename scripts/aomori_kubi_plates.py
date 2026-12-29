"""python -m scripts.aomori_kubi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_kubi import members, head, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"gold":[.8,.4,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Nebuta bow'
        t = np.linspace(0,8,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        count = len(list(head(0)))
        parts = SITES
        start = len(ids)-len(parts)*count
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j,pivot in enumerate(parts):
            angle = -.66*np.sin(np.pi*t/4)**2 * (.5+.5*np.cos(np.pi*(t-j/4)))
            children = [ids[i] for i in range(start,start+count)]
            start += count
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            idx = len(nodes)
            nodes.append(dict(children=children,translation=list(pivot),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            roots.append(idx)
        anim['extras'] = dict(fps=60)
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='927975',ink='172038',sea='009896',gold='ffbf24',scarlet='e83419',
                  snow='ffffff',paper='ffbd86',violet='743799',wire='38261b',pillow='bb6030',
                  stanchion='91512c',stretcher='38bca4',tusk='ffae21',axle='ffc87c',sleeve='d23323')
    path = OUT/'aomori_kubi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.12,.31,-1],[20,12,-8],135,None),
             ('interior',[.5,.92,-1],[32,9,0],27,(2,-3.6)),
             ('section',[-1,.04,0],[20,14,-11],77,(0,20)),
             ('joinery',[.61,.57,-1],[22.4,8.8,-36],8.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-20)&(y<14.18)&~np.isin(roles,["plaster","kawara","taruki","renji","fascia","sill","cap","gable","barge"])
        if i==3:
            keep = (abs(x-22.4)<.6)&(z<-30)&np.isin(roles,['pillow','stanchion','stretcher','tusk'])
            tri[keep&(roles=='pillow'),:,1] += .65
            tri[keep&(roles=='stretcher'),:,0] -= 1.4
            tri[keep&(roles=='tusk'),:,0] += 1.4
            return keep
        return np.ones(len(x),bool)
    compare('aomori_kubi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
