"""python -m scripts.sado_kuruma_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sado_kuruma import members, BAYS, poses
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('shaft','pin'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Gold mountain'
        time = np.linspace(0,21,505)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        paths = [pose for x in BAYS for pose in poses(x,time*2)]
        for group,(p,a) in zip(groups,paths,strict=True):
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p[0]).tolist()
            half = (np.unwrap(a)-a[0])/2
            q = np.column_stack([np.sin(half),half*0,half*0,np.cos(half)])
            for kind,data,fmt in [('translation',p,'VEC3'),('rotation',q,'VEC4')]:
                j = len(anim['channels'])
                out = accessor(data,fmt)
                anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=kind)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='632f21',shaft='bd5b25',cotter='12ada4',hub='f4ac45',board='cf894b',
                  gold='ffbf47',link='41211a',tooth='a7441b',seat='9b3224',lacquer='bf3217',sugi='ed9943')
    path = OUT/'sado_kuruma.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.6,.48,1],[0,16,0],101,None),
             ('interior',[1,.4,.74],[0,20,0],20,None),
             ('section',[1,0,0],[0,17,0],51,(0,0)),
             ('joinery',[.8,.74,1],[0,22,0],7.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x<3.5)&(x>-5)&(y<28)&(y>10)&(abs(z)<6)
        if i==2:
            return abs(x)<6
        if i==3:
            tri[r=='cotter'] += np.sign(x[r=='cotter'])[:,None,None]*[0,-.55,2.45]
            tri[r=='hub'] += [-1.1,2,0]
            return (abs(x)<4)&(y>20)&np.isin(r,['shaft','cotter','hub'])
        return y>-3
    compare('sado_kuruma',tri,rgb,views,filters)


if __name__=='__main__':
    main()
