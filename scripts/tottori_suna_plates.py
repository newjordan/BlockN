"""python -m scripts.tottori_suna_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tottori_suna import members, BAYS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='swivel':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.35,.02]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Seven sand compasses'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,x in enumerate(BAYS):
            a = (4+i)*np.pi*t/48*(-1)**i
            out = accessor(np.column_stack([0*t,np.sin(a),0*t,np.cos(a)]),'VEC4')
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            children = [ids[n] for n in groups[i]]
            moved.update(children)
            p = [x,23,0]
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (np.array(mat[12:15])-p).tolist()
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            nodes.append(dict(children=children,translation=p))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(leg='b45d28',arm='eda259',tusk='079987',amber='ffb940',sand='ffda93',
                  dune='d29b62',seat='346071',gold='ffce54',red='c7301e',cord='29223c',ink='773920')
    path = OUT/'tottori_suna.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.62,-1],[0,9,0],170,None),
             ('interior',[-.46,.32,-1],[1,9,3],36,(2,-9)),
             ('section',[-1,.04,.01],[0,12,0],57,(0,-1)),
             ('joinery',[.54,.5,-1],[0,24.7,2.4],5.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>-9)
        if i==2:
            return (x>-1)&(x<11)
        if i==3:
            keep = (abs(x)<1)&(z>.7)&np.isin(roles,['leg','arm','tusk'])
            tri[roles=='arm'] -= [1.7,0,0]
            tri[roles=='tusk'] += [1.55,.5,0]
            return keep
        return y>-3
    compare('tottori_suna',tri,rgb,views,filters)


if __name__=='__main__':
    main()
