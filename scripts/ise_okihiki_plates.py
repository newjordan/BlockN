"""python -m scripts.ise_okihiki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ise_okihiki import members, starts, stroke
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='hinoki':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Okihiki'
        time = np.linspace(0,11,265)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,start) in enumerate(zip(groups,starts(),strict=True)):
            children = [ids[n] for n in group]
            moved.update(children)
            delta = np.zeros((len(time),3))
            delta[:,2] = stroke(time,i)
            out = accessor(delta,'VEC3')
            kind = 'translation'
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='dc984e',mune='913725',gold='ffce48',reed='b78448',rush='946536',
                  straw='c89552',panel='ffe0a4',gable='ebbe7b',column='b66632',pale='efcb96',
                  rail='af6a33',chigi='ffdb9a',billet='dfab67',cap='46352b',dais='ac4921')
    COLORS.update(way='bd9361',gravel='889488',runner='a44521',drive='ffc126',bolster='16857b',
                  binding='f8cd7c',hinoki='d8984e',seal='cb361d',white='fff4d9',beni='c23422',
                  crest='ffb428',boot='252c31',shide='fffcf0',court='c1b59f',hashira='c74b29')
    path = OUT/"ise_okihiki.glb"
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.74,-1],[0,6,0],141,None),
             ('interior',[.62,.49,-1],[0,10,44],37,None),
             ('section',[1,0,0],[0,11,0],124,(0,0)),
             ('joinery',[.64,.86,-1],[0,1,2],10,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<17)&(z>26)&~np.isin(roles,['reed','rush','straw','taruki','billet','cap','chigi','gold','panel','gable'])
        if i==2:
            return abs(x)<11
        if i==3:
            keep = (abs(x)<3)&(abs(z-2)<6)&np.isin(roles,['runner','drive','bolster'])
            tri[roles=='drive'] += [-1,1.5,0]
            tri[roles=='bolster'] += [0,.74,0]
            return keep
        return y>-1
    compare('ise_okihiki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
