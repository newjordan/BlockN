"""python -m scripts.toyohashi_fude_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyohashi_fude import members, pivots, stroke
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
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Fude'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,(_,pivot,axis)) in enumerate(zip(groups,pivots(),strict=True)):
            angle = stroke(time,i)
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
    COLORS.update(stile='91371d',bonnet='168883',pillow='edaa57',dog='ff6334',
                  gilt='ffbf25',barrel='972a16',court='bab1a1',journal='43373d',ivory='fff2dc',
                  ink='242337',tine='f8d292',bamboo='dfa451',hashira='a9361e',plate='176263')
    path = OUT/'toyohashi_fude.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.42,-1],[0,19,0],102,None),
             ('interior',[.66,.72,-1],[26,1.55,-3],6,None),
             ('section',[0,0,-1],[0,24,0],99,(2,-3)),
             ('joinery',[1,.57,-.65],[27.3,1.72,-3.78],2.45,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (roles=="board") | (x<32)&(x>19)&(z<0)&(z>-6)&(y<4)
        if i==3:
            keep = (abs(x-27.3)<.41)&np.isin(roles,['stile','dog','bonnet','pillow','journal'])&(abs(z+3.78)<.71)
            tri[roles=='dog'] += [.68,0,0]
            tri[roles=='bonnet'] += [0,.66,0]
            tri[roles=='journal'] += [0,.31,0]
            return keep
        return y>-1
    compare('toyohashi_fude',tri,rgb,views,filters)


if __name__=='__main__':
    main()
