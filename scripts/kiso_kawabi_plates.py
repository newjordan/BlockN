"""python -m scripts.kiso_kawabi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_kawabi import members, passage, LANES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='eye' or r=='bark' and len(groups)%2:
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Kawabi'
        time = np.linspace(0,14,337)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==2*len(LANES)
        for j,group in enumerate(groups):
            i,raft = divmod(j,2)
            x = LANES[i]
            a,z = passage(time,i)
            p = np.array([x,0,-17] if raft else [x-4.5,0,0])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            zero = np.zeros_like(a)
            if raft:
                out = accessor(np.column_stack([zero+x,zero,z]),'VEC3')
            else:
                out = accessor(np.column_stack([zero,-np.sin(a/2),zero,np.cos(a/2)]),'VEC4')
            kind = 'translation' if raft else 'rotation'
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(road='c9b390',river='32818c',tile='495769',boards='bc8857',lattice='44241a',
                  pile='985025',shoe='e39341',drift='fec32b',peg='218c94',journal='682a18',
                  eye='ab3824',boom='dc8736',crest='fff4d9',stripe='be311d',silk='fffaeb',sun='dc2312',
                  bark='ae6835',grain='ffe0a0',binding='f0b948',dolphin='513128')
    path = OUT/'kiso_kawabi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.79,-1],[0,5,28],128,None),
             ('interior',[-.55,.54,-1],[0,13,61],36,(2,57)),
             ('section',[.3,.35,-1],[-1,0,0],13,(2,-.04)),
             ('joinery',[.68,.64,-1],[-4.5,-1.3,0],5.5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<14)&(abs(z-61)<13)&(y<21)&~np.isin(roles,['kawara','road'])
        if i==2:
            return (x>-5.3)&(x<4.8)&(abs(z)<1)&(roles!='river')
        if i==3:
            keep = (abs(x+4.5)<1)&(abs(z)<1)&np.isin(roles,['pile','shoe','peg','drift','journal','eye','capstone'])
            for r,d in [('drift',[1.3,0,0]),('peg',[0,0,-1.3]),('shoe',[0,1,0]),
                        ('journal',[0,1,0]),('eye',[0,1,0]),('capstone',[0,1.16,0])]:
                tri[keep&(roles==r)] += d
            return keep
        return y>-4
    compare('kiso_kawabi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
