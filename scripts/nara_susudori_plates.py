"""python -m scripts.nara_susudori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara_susudori import members, pivots
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='arbor':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Susudori'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,(_,pivot,axis)) in enumerate(zip(groups,pivots(),strict=True)):
            angle = .42*np.sin(time*np.pi/4)*(-1)**i
            q = np.column_stack([np.outer(np.sin(angle/2),axis),np.cos(angle/2)])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            out = accessor(q,'VEC4')
            kind = 'rotation'
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ff9819',fork='a54422',pillow='18868e',tongue='efaa54',peg='ffcb28',
                  soot='222634',clay='b55c3d',bowl='da8639',hearth='61524e',vermillion='ba3721',
                  gold='ffbf38',court='d1c3ae',gravel='918b83',journal='824b2b',hanger='e8974d')
    path = OUT/'nara_susudori.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.58,-1],[0,9,0],99,None),
             ('interior',[.45,.23,-1],[0,2.7,-24],10,(2,-27)),
             ('section',[1,0,0],[0,16,0],73,(0,0)),
             ('joinery',[.7,.42,-1],[1.66,3.51,-24],2.9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<8)&(z<-17)&(y<8)
        if i==3:
            keep = (abs(x-1.66)<.35)&np.isin(roles,['fork','peg','tongue','pillow','journal'])&(abs(z+24)<1)
            tri[roles=='peg'] += [.62,.0496,0]
            tri[roles=='tongue'] += [0,.36,0]
            tri[np.isin(roles,['pillow','journal'])] += [0,.56,0]
            return keep
        return y>-1
    compare('nara_susudori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
