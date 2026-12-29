"""python -m scripts.nara_tokae_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara_tokae import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role=='lower':
                start = i
                pivot = m.bounds.mean(0)
            if role=='bearing':
                groups.append((start,i,pivot))
            yield role,m
    export(path,stream,emission={'amber':[1,.27,.04],'paper':[1,.73,.32]})

    rotate_groups(path,groups,'Lamp mandala')


def rotate_groups(path,groups,label,*,swing=None,phase_step=None):
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = label
        t = np.linspace(0,4,129)
        a = np.pi*t/2
        if phase_step is not None:
            waves = [swing*np.sin(a-i*phase_step) for i in range(len(groups))]
        if swing is not None:
            a = swing*np.sin(a)
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spins = {d:accessor(np.column_stack([zero,d*np.sin(a/2),zero,np.cos(a/2)]),'VEC4') for d in (-1,1)} if phase_step is None else {}
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for index,(start,end,pivot) in enumerate(groups):
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            def channel(target,out):
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            if phase_step is None:
                channel('rotation',spins[-1 if index%2 else 1])
            else:
                half = waves[index]/2
                channel('rotation',accessor(np.column_stack([zero,np.sin(half),zero,np.cos(half)]),'VEC4'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'rotors')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='397479',mast='c1351a',rail='cd3418',arm='b53918',masu='e8a644',
                  amber='ff7828',paper='ffe696',rib='ab4926',lacquer='381723',walk='c38046',
                  lower='c04d21',upper='228883',drive='884124',pin='ffb322',sorin='ffc34b',
                  boss='b83316',journal='dfa344',bearing='2b6157',rim='b13520',dais='80786c')
    path = OUT/'nara_tokae.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.40,-1],[0,34,0],104,None),
             ('interior',[.47,.52,-1],[0,3,0],23,None),
             ('section',[1,.03,.02],[0,39,0],88,None),
             ('joinery',[.86,1.4,-1],[0,6.45,0],4.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(abs(z)<10)&(y<7)&(y>-.26)&((z>0)|~np.isin(roles,['mast','rail','baluster']))
        if i==2:
            return (x<1)&(x>-14)&(abs(z)<14)
        if i==3:
            beams = np.isin(roles,['lower','upper'])
            tri[beams] = np.clip(tri[beams],[-1.45,-10,-1.45],[1.45,100,1.45])
            keep = (abs(x)<5.1)&(abs(z)<5.1)&(y<8)&(y>4.8)&np.isin(roles,['lower','upper','pin','drive','boss','journal','bearing'])
            tri[roles=='upper'] += [0,.85,0]
            tri[roles=='pin'] += [1,1.45,0]
            tri[roles=='drive'] += [0,1.45,0]
            tri[roles=='bearing'] += [0,-.47,0]
            return keep
        return np.ones(len(x),bool)
    compare('nara_tokae',tri,rgb,views,filters)


if __name__=='__main__':
    main()
