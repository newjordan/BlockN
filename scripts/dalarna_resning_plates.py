"""python -m scripts.dalarna_resning_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dalarna_resning import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role=='arbor':
                start = i
                pivot = m.bounds.mean(0)
            if role=='eye' and start is not None:
                groups.append((start,i,pivot))
                start = None
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Raising green'
        t = np.linspace(0,12,193)
        a = -.7*(1-np.cos(t*np.pi/6))
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spin = accessor(np.column_stack([np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,pivot in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            def channel(target,out):
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            channel('rotation',spin)
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'trees')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(green='789568',red='ae3021',cream='fbe7c7',slate='394855',mast='8e3726',
                  knee='be743b',rail='f9ca79',king='ad3826',ridge='b23721',birch='fff6dc',
                  leaf='227956',flower='ff4727',gold='ffbc21',yard='d8a34a',back='9e4425',
                  front='22747c',bow='ffbb21',tenon='eed29e',arbor='b97f48',eye='793b26')
    path = OUT/'dalarna_resning.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.65,-1],[0,16,5],215,None),
             ('interior',[.38,.15,-1],[0,18,30],51,None),
             ('section',[.05,.04,-1],[0,17,30],43,None),
             ('joinery',[1,.62,-1],[0,3,6],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<19)&(z>16)&~np.isin(roles,['cream','red','slate','green'])
        if i==2:
            return (abs(x)<19)&(z>29)&(z<36)
        if i==3:
            keep = (abs(x)<2)&(z>5)&(z<7)&np.isin(roles,['back','front','tenon','bow','arbor'])
            tri[roles=='back'] -= [0,0,.98]
            tri[roles=='front'] += [0,0,.98]
            tri[roles=='tenon'] += [0,.48,0]
            tri[roles=='bow'] += [1.15,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('dalarna_resning',tri,rgb,views,filters)


if __name__=='__main__':
    main()
