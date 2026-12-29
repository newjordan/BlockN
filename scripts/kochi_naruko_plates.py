"""python -m scripts.kochi_naruko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kochi_naruko import members, tongue, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"gold":[.8,.4,.05]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Yosakoi'
        t = np.linspace(0,8,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        count = len(list(tongue(1,0)))
        parts = list(groups())
        start = len(ids)-len(parts)*count
        impacts = []
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j,s,k,pivot in parts:
            # Phased 2 Hz strikes, staggered by lane; eight frames between faces.
            phase = np.arange(len(t))-5*j-3*k-(0 if s<0 else 8)
            angle = -s*.94*np.abs(np.sin(np.pi*phase/30))
            impacts.append(np.flatnonzero(phase%30==0).tolist())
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
        anim['extras'] = dict(fps=60,impactFramesByChannel=impacts)
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='a69791',ink='16213b',gold='ffc428',scarlet='db2915',snow='fff2dc',
                  eye='33b99d',axle='ffb058',hammer='bd4225',ear='954222',ring='fac329')
    path = OUT/'kochi_naruko.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.18,.44,-1],[20,11,-7],137,None),
             ('interior',[.5,.92,-1],[32,9,0],27,(2,-3.6)),
             ('section',[-1,.04,0],[20,14,-11],77,(0,20)),
             ('joinery',[.61,.57,-1],[20,13,-35.76],9.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-20)&(y<14.18)&~np.isin(roles,["plaster","kawara","taruki","renji","fascia","sill","cap","gable","barge"])
        if i==3:
            keep = (abs(x-20)<3)&(z<-35)&np.isin(roles,['axle','ring','ear','eye'])
            for role,d in [('ring',1.1),('axle',-1.1)]:
                tri[keep&(roles==role),:,0] += d
            tri[keep&(roles=='eye'),:,1] -= 1.25
            tri[keep&(roles=='ear'),:,1] += 1.15
            return keep
        return np.ones(len(x),bool)
    compare('kochi_naruko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
