"""python -m scripts.naniwa_togyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.naniwa_togyo import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='trunnion':
                p = m.bounds.mean(0)
            if role=='trunnion':
                start = i
            if role=='nose':
                groups.append((start,i+1,p))
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Tenjin embarkation'
        t = np.linspace(0,8,129)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,p in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            a = (np.pi/4)*np.sin(np.pi*np.clip((t-1-p[0]/18)/6,0,1))**2
            q = np.zeros((len(t),4))
            q[:,0] = np.sin(a)
            q[:,3] = np.cos(a)
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'aprons')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='28617b',hinoki='e5af74',floor='bd6636',futtock='edb770',tusk='982417',
                  chochin='ffb737',hashira='c83219',rail='ce3321',silk='d52b29',gold='ffc546',
                  strake='502b1e',leaf='e8a761',koshi='ae4524',kawara='304451')
    path = OUT/'naniwa_togyo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.46,.64,-1],[0,6,0],94,None),
             ('interior',[.55,.31,-1],[0,4,1],17,None),
             ('section',[1,.03,-.04],[0,9,-9],44,None),
             ('joinery',[.43,.75,-1],[4,1,0],4.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<5)&(z<8)&(y<8.1)&(z>-2.8)&~np.isin(r,["wale","standard","silk","rail","strake","bottom","kawara","taruki","fascia"])&(r!='river')
        if i==2:
            return (x<.1)&(x>-6)&(r!='river')&(z<10)
        if i==3:
            keep = (x>0)&(abs(z)<.4)&np.isin(r,['floor','tusk','futtock'])
            tri[r=='futtock'] += [1.35,0,0]
            tri[r=='tusk'] += [0,1.05,-.42]
            return keep
        return np.ones(len(x),bool)
    compare('naniwa_togyo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
