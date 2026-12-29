"""python -m scripts.roros_ring_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros_ring import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role=='headstock':
                start = i
                pivot = m.bounds.mean(0)
            if role=='seat' and start is not None:
                groups.append((start,i,pivot))
                start = None
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Winter peal'
        t = np.linspace(0,4,129)
        a = .85*np.sin(np.pi*t)
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spins = {d:accessor(np.column_stack([d*np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4') for d in (-1,1)}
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
            channel('rotation',spins[-1 if index%2 else 1])
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'bells')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='abbfcc',mast='6c3522',plate='ad3921',stave='963b29',batten='552c25',
                  shake='374354',snow='eeeef6',vane='ffbb37',spire='be741f',rail='d99e54',
                  headstock='a33920',bronze='de9337',crown='fcc456',stem='2a2222',hammer='513527',
                  cap='247679',seat='bb5325',trenail='ffbd32',journal='e5aa6b',prop='854124')
    path = OUT/'roros_ring.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.31,-1],[0,44,0],169,None),
             ('interior',[.45,.41,-1],[0,4,-10],23,None),
             ('section',[.08,.04,-1],[0,47,-10],105,None),
             ('joinery',[1,.6,-.77],[2.45,6.4,-10],4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>-17)&(z<1)&(y<7.6)&~np.isin(roles,["plate","mast","knee","stave","rail","batten"])&(y>-.28)
        if i==2:
            return (abs(x)<14)&(z>-12)
        if i==3:
            keep = (x>1)&(x<3.1)&(y<7)&np.isin(roles,['seat','cap','trenail','journal'])
            tri[roles=='cap'] += [0,1.08,0]
            tri[roles=='trenail'] += [.94,0,0]
            tri[roles=='journal'] += [-.62,.29,0]
            return keep
        return np.ones(len(x),bool)
    compare('roros_ring',tri,rgb,views,filters)


if __name__=='__main__':
    main()
