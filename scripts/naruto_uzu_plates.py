"""python -m scripts.naruto_uzu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.naruto_uzu import members, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='axle':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Flood and ebb'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            x = SITES[i]
            phase = (4+i%4)*np.pi*(1-np.cos(t*np.pi/12))*(-1)**i
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-x,0,8]))
            parent = dict(name=f'vane{i}',children=[len(nodes)-1],translation=[x,0,-8])
            target = 'rotation'
            out = accessor(np.column_stack([zero,np.sin(phase/2),zero,np.cos(phase/2)]),'VEC4')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='15536a',foam='a1e9dc',rail='db2920',lamp='ffb034',gold='ffbb21',
                  east='b26b35',west='bf763a',mat='d9ac5c',desk='8e2316',paper='ffedc1',dial='265169',lock='e83a16',bush='259099',thrust='ffbb36',axle='663229',
                  silk='e82314',arrow='ffb137',paddle='df8233',arm='512622')
    path = OUT/'naruto_uzu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.69,-1],[0,13,-4],116,None),
             ('interior',[.28,.83,-1],[0,7,9],25,None),
             ('section',[1,.02,-.02],[0,24,5],57,None),
             ('joinery',[.48,.62,-1],[0,5.98,-8],4.4,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>1)&(y<9.4)&(y>5.7)
        if i==2:
            return (x<.35)&(x>-12)&(roles!='sea')
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['axle','bush','thrust','lock','east','west'])
            tri[roles=='east'] += [.85,0,0]
            tri[roles=='west'] -= [.85,0,0]
            tri[roles=='lock'] += [1.29,.72,0]
            tri[roles=='thrust'] += [0,.59,0]
            return keep
        return np.ones(len(x),bool)
    compare('naruto_uzu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
