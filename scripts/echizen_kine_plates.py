"""python -m scripts.echizen_kine_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_kine import members, SITES, phase
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('shaft','shoe'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Kine'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==48
        for i,group in enumerate(groups):
            site = np.array(SITES[i//16])
            j = i%16
            angle = time*np.pi/4
            if j:
                lift = .32*(np.cos(angle+phase(j-1))-np.cos(phase(j-1)))
                q = np.column_stack([0*time,lift,0*time])
                pivot = np.zeros(3)
            else:
                pivot = site+[0,4.5,0]
                q = np.column_stack([np.sin(angle/2),0*time,0*time,np.cos(angle/2)])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            out = accessor(q,'VEC3' if j else 'VEC4')
            kind = 'translation' if j else 'rotation'
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cam='d94719',shoe='e5ae44',kine='ffcf85',journal='13787f',leg='923728',tusk='ffb420',
                  saddle='dc9851',washi='fff0cd',deck='ae7347',bank='696453',race='248ba1',red='ae341d',bucket='da8737')
    path = OUT/'echizen_kine.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.55,-.65],[0,10,23],94,None),
             ('interior',[.6,.24,-1],[5,3,0],12,(2,-3)),
             ('section',[-1,0,0],[0,11,23],76,(0,0)),
             ('joinery',[.55,.42,-1],[1,4.12,0],3.1,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-5)<8)&(z<7)&(y<9)
        if i==3:
            keep = (abs(x-1)<.5)&np.isin(roles,['journal','leg','tusk','cheek','saddle'])&(z<1)
            tri[roles=='journal'] += [0,.31,0]
            tri[roles=='tusk'] += [0,0,-.62]
            return keep
        return y>-7
    compare('echizen_kine',tri,rgb,views,filters)


if __name__=='__main__':
    main()
