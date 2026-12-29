"""python -m scripts.hakone_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakone_ogi import members, fold, CENTERS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=="eye" and (not groups or len(groups[-1])==10):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Hakone'
        time = np.linspace(0,10,241)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==7*len(CENTERS)
        for j,group in enumerate(groups):
            a = fold(*divmod(j,7),time)
            p = np.array([CENTERS[j//7],2,0])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            zero = np.zeros_like(a)
            out = accessor(np.column_stack([zero,zero,np.sin(a/2),np.cos(a/2)]),'VEC4')
            kind = 'rotation'
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(road='cdb28e',bank='827858',eye='da782b',peg='ffc329',spindle='ae3823',
                  cheekpost='ab6734',liner='217f87',gold='ffe269',indigo='183963',red='bc301d',
                  rib='e8a244',shaft='502620',lotus='a6a297',soseki='807e71')
    path = OUT/'hakone_ogi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.41,-1],[0,12,24],136,None),
             ('interior',[-.48,.45,-1],[0,8,17],34,(2,14)),
             ('section',[.12,.16,-1],[6,2.3,0],11,(2,0)),
             ('joinery',[.7,.55,1],[6,2,1.45],3.45,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<18)&(abs(z-17)<10)&(y<17)&(roles!='kawara')
        if i==2:
            return (abs(x-6)<5)&(abs(z)<2)&(roles!='road')
        if i==3:
            keep = (abs(x-6)<1)&(z>.4)&np.isin(roles,['cheekpost','peg','spindle','liner','eye'])
            for r,d in [('peg',[0,.7,.68]),('cheekpost',[0,-.26,-.42]),('spindle',[0,0,.65]),('liner',[0,0,-.32])]:
                tri[keep&(roles==r)] += d
            mask = keep&(roles=='eye')
            tri[mask,:,2] += (.22+.074*np.rint((z[mask]-.955)*10))[:,None]
            return keep
        return y>-4
    compare('hakone_ogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
