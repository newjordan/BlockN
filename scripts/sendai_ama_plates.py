"""python -m scripts.sendai_ama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_ama import members, hinge, STATIONS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='eye':
                groups.append([])
            if groups and len(groups[-1])<38:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Milky Way relay'
        t = np.linspace(0,12,289)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,g in enumerate(groups):
            i,j = divmod(k,5)
            p,axis = hinge(STATIONS[i],j)
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'star-{i}-{j}',translation=p,children=[len(nodes)-1]))
            half = -np.deg2rad(31)*np.sin(np.pi*np.clip((t-i)/6,0,1))**2
            out = accessor(np.column_stack([np.sin(half)[:,None]*axis,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='65615d',boss='cf6631',eastkey='ffbe39',northkey='234069',dropper='ecac63',
                  gold='ffc438',red='bf331f',rose='f34365',jade='13ab85',iris='9854ce',sky='299ddd',
                  amber='fa7816',paper='fff1c9',kawara='354862',bamboo='fbc351',eye='ffaf32')
    path = OUT/'sendai_ama.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.69,-.52],[0,12,0],138,None),
             ('interior',[.35,-.9,-.42],[0,19,0],21,None),
             ('section',[1,.03,-.07],[0,14,0],62,None),
             ('joinery',[.68,.59,-1],[0,20.48,0],8.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(abs(z)<15)&(y>1)
        if i==2:
            return (x<.3)&(x>-8)&(roles!='court')
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['boss','eastkey','northkey','dropper'])
            tri[roles=='eastkey'] += [2.85,0,0]
            tri[roles=='northkey'] += [0,0,-2.85]
            tri[roles=='dropper'] += [0,1.85,0]
            return keep
        return np.ones(len(x),bool)
    compare('sendai_ama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
