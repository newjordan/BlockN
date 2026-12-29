"""python -m scripts.matsue_funa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_funa import members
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
        anim['name'] = 'Lake stair closure'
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
            a = (np.pi/4)*np.sin(np.pi*np.clip((t-1-p[0]/48)/6,0,1))**2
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
    COLORS.update(lake='346681',bank='90866a',lacquer='322927',pillar='ac3920',
                  bed='9a4926',cap='cd8146',bush='5f281e',bowkey='ffbc38',
                  leaf='e5ac68',hub='a64021',trunnion='f4cf87',rail='bd321b',tread='dfa762')
    path = OUT/'matsue_funa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.65,-1],[0,3,-26],148,None),
             ('interior',[.64,.53,-1],[0,-2,-42],23,None),
             ('section',[1,.05,-.03],[0,6,-27],96,None),
             ('joinery',[1,.67,-.53],[2.1,-8,-64],3.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<4)&(z<-32)&(z>-53)&(y<4.6)&(roles!='kawara')
        if i==2:
            return ((x<.1)&(x>-5.8)&(roles!='lake'))|np.isin(roles,['bank','promenade'])
        if i==3:
            keep = (x>1.79)&(abs(z+64)<1)&np.isin(roles,['cap','bed','bush','bowkey','trunnion'])
            tri[roles=='cap'] += [0,.68,0]
            tri[roles=='bed'] -= [0,.47,0]
            tri[roles=='bowkey'] += [.68,.23,0]
            return keep
        return np.ones(len(x),bool)
    compare('matsue_funa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
