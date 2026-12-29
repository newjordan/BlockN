"""python -m scripts.maramures_valtoare_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_valtoare import STATIONS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='axle':
                groups.append([])
            if r in ('axle','spoke','hub','felloe','paddle'):
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Fulling race'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,pivot) in enumerate(zip(groups,STATIONS,strict=True)):
            children = [ids[n] for n in group]
            moved.update(children)
            for j in children:
                mat = nodes[j]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            roots.append(len(nodes))
            a = np.pi*t*(2+i)/24
            out = accessor(np.column_stack([0*t,0*t,np.sin(a),np.cos(a)]),'VEC4')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(children=children,translation=pivot))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(race='2c9aa3',fall='82e2ee',bank='728040',fir='423237',bark='603c35',cedar='99502a',
                  gold='ffb733',cream='fff1c9',red='dd231d',indigo='245497',log='bd7339',oak='8d361a',
                  bed='e88732',bonnet='a62e15',drift='ffdf57',spoke='ec943b',paddle='e46622',felloe='ffd071')
    name = 'maramures_valtoare'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.43,.36,-1],[0,14,9],119,None),
             ('interior',[.42,.45,-1],[0,9,11],23,None),
             ('section',[0,0,-1],[0,16,9],35,(2,10)),
             ('joinery',[.65,.42,-1],[0,7.18,-2.65],5.55,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<2)&(z<0)&np.isin(r,['bed','bonnet','drift'])
            tri[keep&(r=='bonnet'),:,1] += 1.25
            tri[keep&(r=='drift'),:,1] += 2.15
            return keep
        if i==1:
            return (abs(x)<9)&(z>3.8)&(y<16.45)&~np.isin(r,['log','cedar'])
        if i==2:
            return (abs(x)<10.5)&~((r=="cedar")&(z>19.85)&(z<20.15)&(y>16))&(r!="log")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
