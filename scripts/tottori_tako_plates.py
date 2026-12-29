"""python -m scripts.tottori_tako_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tottori_tako import members, STATIONS, HEIGHT
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('swivel','hub'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sea breeze'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            x = STATIONS[i//2]
            wave = np.pi*t/12-i//2*np.pi/3
            angle = np.radians(19*np.sin(2*wave) if i%2 else 24*np.sin(wave))
            q = np.zeros((len(t),4))
            q[:,1-i%2],q[:,3] = np.sin(angle/2),np.cos(angle/2)
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-x,-HEIGHT,0]))
            parent = dict(name=f'wind{i}',children=[len(nodes)-1])
            if i%2:
                nodes[-2]['children'].append(len(nodes))
            else:
                parent['translation'] = [x,HEIGHT,0]
                roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sand='ebc98d',dune='d39b55',seat='a84824',gold='ffcd43',sun='ff5022',silk='fff5cf',
                  coral='961f32',indigo='17375c',jade='086263',swivel='a23318',arm='ad4424',
                  hub='106472',shoe='b95421',mast='e9aa55',peg='ffdf43',pin='47201b',mat='e96232',lamp='ffb536')
    path = OUT/'tottori_tako.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.49,-1],[0,11,4],148,None),
             ('interior',[.55,.45,-1],[0,4,24],22,None),
             ('section',[-1,.06,-.04],[0,11,3],68,None),
             ('joinery',[.68,.42,-1],[0,4.93,0],6.1,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>16)&(z<35)&(y<7)&(y>0)
        if i==2:
            return (abs(x)<2.2)&(roles!='sand')
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,'pivot swivel bridge arm ear pin hub shoe mast peg'.split())
            tri[roles=='peg'] += [0,0,-1.14]
            tri[roles=='pin'] += [1.65,0,0]
            tri[roles=='pivot'] -= [0,1.36,0]
            tri[:,:,1][roles=='mast'] = np.minimum(tri[:,:,1][roles=='mast'],6.95)
            tri[roles=='mast'] += [0,.83,0]
            return keep
        return np.ones(len(x),bool)
    compare('tottori_tako',tri,rgb,views,filters)


if __name__=='__main__':
    main()
