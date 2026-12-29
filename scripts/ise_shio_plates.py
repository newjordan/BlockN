"""python -m scripts.ise_shio_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ise_shio import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = {r:[] for r in ('sea','lever','float','tray')}
    def stream():
        current = None
        for i,(r,m) in enumerate(members()):
            if r=='sea' or current and r in groups:
                current = r
            if current:
                groups[current].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Spring tide'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        h = 1.5*np.sin(t*np.pi/12)
        half = np.arcsin(h/6)/2
        zero = h*0
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(role,g) in enumerate(groups.items()):
            children = [ids[n] for n in g]
            moved.update(children)
            parent = dict(name=role,children=children)
            if role=='lever':
                nodes.append(dict(children=children,translation=[0,-10,0]))
                parent.update(children=[len(nodes)-1],translation=[0,10,0])
                target = 'rotation'
                out = accessor(np.column_stack([np.sin(half),zero,zero,np.cos(half)]),'VEC4')
            else:
                target = 'translation'
                sign = -1 if role=='tray' else 1
                dz = zero if role=='sea' else sign*6*(1-np.cos(2*half))
                out = accessor(np.column_stack([zero,sign*h,dz]),'VEC3')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(offering='fffdf0',sea='267688',deck='bd8758',lever='de823c',arbor='643727',key='f65021',
                  journal='25928e',bearing='393452',standard='b33621',tray='be2414',salt='fffdf0',
                  stud='ffbd23',band='ffc534',reed='cda258',rush='b5803b',straw='e5b769',panel='e7b678')
    path = OUT/'ise_shio.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.46,-1],[0,9,12],179,None),
             ('interior',[.45,.37,-1],[0,11,25],32,None),
             ('section',[1,.02,.01],[0,10,14],53,None),
             ('joinery',[.66,.55,-1],[0,10.5,0],7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<15)&(z>9)&(z<38)&(y<18)&(y>3)&~((z<20)&(y>8))
        if i==2:
            return (abs(x)<2.1)&(roles!='sea')
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['lever','arbor','key','journal','bearing'])
            for r,d in [('journal',.53),('bearing',1.52)]:
                tri[roles==r] += np.sign(x[roles==r])[:,None,None]*[d,0,0]
            tri[roles=='key'] += [0,0,-1.4]
            tri[roles=="lever",:,2] = np.clip(tri[roles=="lever",:,2],-.95,.95)
            tri[roles=="lever"] += [0,1.35,0]
            return keep
        return np.ones(len(x),bool)
    compare('ise_shio',tri,rgb,views,filters)


if __name__=='__main__':
    main()
