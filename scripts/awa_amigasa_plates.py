"""python -m scripts.awa_amigasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_amigasa import members, crown, hoop, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Awa: roll and pitch'
        t = np.linspace(0,8,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        n,b = len(list(hoop())),len(list(crown()))
        start = len(ids)-len(SITES)*(n+b)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]

        def group(children,pivot,angle,axis):
            q = np.zeros((len(t),4))
            q[:,axis],q[:,3] = np.sin(angle/2),np.cos(angle/2)
            idx = len(nodes)
            nodes.append(dict(children=children,translation=list(pivot),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            return idx

        for j,p in enumerate(SITES):
            phase = np.pi*(t-j/5)/4
            frame,hat = [],[]
            for k in range(n+b):
                idx = ids[start+k]
                mat = nodes[idx]['matrix']
                pivot = p
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
                (frame if k<n else hat).append(idx)
            start += n+b
            frame.append(group(hat,(0,0,0),.22*np.sin(2*phase),2))
            roots.append(group(frame,p,.36*np.cos(phase),0))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='ffdd87',amber='e9a744',silk='f83219',indigo='123466',street='ab9888',
                  lacquer='cb361a',gilt='ffca29',bed='93391d',lid='ffad38',binding='116466',
                  pivot='f06229',stile='934229',pin='de4422',stop='ffc321',yoke='087785')
    path = OUT/'awa_amigasa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.44,-1],[20,11,-6],133,None),
             ('interior',[.5,.92,-1],[32,9,0],27,(2,-3.6)),
             ('section',[-1,.04,0],[20,13,-5],115,(0,20)),
             ('joinery',[.62,1,-.83],[20,9,-47],10.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-20)&(y<14.18)&~np.isin(roles,['plaster','kawara','taruki','renji','fascia','sill','cap','gable','barge'])
        if i==3:
            keep = (abs(x-20)<5)&(abs(z+47)<5)&np.isin(roles,['bed','lid','binding','stile','pivot','keeper','yoke','pin','stop'])
            tri[keep&(roles=='lid'),:,1] += 1.32
            tri[keep&(roles=='bed'),:,1] -= 1.15
            return keep
        return np.ones(len(x),bool)
    compare('awa_amigasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
