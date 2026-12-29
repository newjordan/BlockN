"""python -m scripts.uji_kagaribi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_kagaribi import FLEET, HEIGHT, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='cheek' and (not groups or len(groups)%2==0) or r=='chain':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'flame':[1,.37,.01],'ember':[1,.06,0]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'River of fire'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        zero = 0*t
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            x,z = FLEET[i//2]
            children = [ids[n] for n in g]
            moved.update(children)
            angle = .17*np.sin(t*np.pi/4)*(1 if i//2%2 else -1)
            if not i%2:
                nodes.append(dict(children=children,translation=[-x,-HEIGHT,-z]))
                parent = dict(name=f'jib{i//2}',children=[len(nodes)-1],translation=[x,HEIGHT,z])
                target = 'rotation'
                out = accessor(np.column_stack([np.sin(angle/2),zero,zero,np.cos(angle/2)]),'VEC4')
            else:
                parent = dict(name=f'fire{i//2}',children=children)
                target = 'translation'
                out = accessor(np.column_stack([zero,6*np.sin(angle),6*(1-np.cos(angle))]),'VEC3')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='196678',deck='c49361',board='cf9355',cheek='d7904a',peg='ce3015',crosshead='75422e',
                  hub='288581',mast='b33b23',flame='ffda36',ember='ff5314',cage='472e31',rail='bf2717',
                  mat='eed49a',cushion='397782',vermilion='d13322',renji='a76535',rib='ad3621',gold='ffc640')
    path = OUT/'uji_kagaribi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.19,.58,-1],[0,10,0],147,None),
             ('interior',[.42,.57,-1],[44,6,-18],31,None),
             ('section',[1,.04,-.03],[0,8.5,1],24,None),
             ('joinery',[.63,.62,-1],[0,4.45,-6],4,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-44)<11)&(abs(z+18)<9.1)&(y<8.7)&(y>4)&~((z<-24)&(y>5))
        if i==2:
            return (abs(x)<1.95)&(abs(z)<12)&(roles!='river')
        if i==3:
            keep = (abs(x)<2)&(abs(z+6)<4)&np.isin(roles,['cheek','peg','crosshead'])
            tri[roles=='peg'] += [0,.99,0]
            tri[roles=='crosshead'] += [0,0,-1.03]
            tri[roles=='cheek',:,2] = np.minimum(tri[roles=='cheek',:,2],-4.7)
            return keep
        return np.ones(len(x),bool)
    compare('uji_kagaribi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
