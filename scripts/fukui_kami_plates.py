"""python -m scripts.fukui_kami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.fukui_kami import members, SITES, HEIGHT
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('arbor','shoe'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Kozo beating'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            x,z = SITES[i//3]
            phase = t*np.pi/12*(4+abs(z)//4)
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            parent = dict(name=f'clock{i}',children=children)
            if i%3==0:
                nodes.append(dict(children=children,translation=[0,-HEIGHT,-z]))
                parent.update(children=[len(nodes)-1],translation=[0,HEIGHT,z])
                target = 'rotation'
                out = accessor(np.column_stack([np.sin(phase/2),zero,zero,np.cos(phase/2)]),'VEC4')
            else:
                target = 'translation'
                offset = .4 if i%3==2 else -.4
                # Polygon support, not ideal circle: seat on the highest of 48 vertices.
                pitch = np.pi/24
                support = np.cos(phase-np.rint(phase/pitch)*pitch)
                lift = support-1+offset*(np.cos(phase)-1)
                out = accessor(np.column_stack([zero,lift,zero]),'VEC3')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stream='235767',washi='ffeacf',paper='fff6e6',hub='df8725',pin='ed331a',
                  cam='bb4926',arbor='563622',neck='3a8e88',shoe='e2a03a',ram='b05822',
                  mallet='413533',guide='266961',vat='863c27',pulp='ffefa5',bearing='243339')
    path = OUT/'fukui_kami.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.53,-1],[0,10,0],108,None),
             ('interior',[.51,.38,-1],[0,2,-1],12,None),
             ('section',[.01,.01,-1],[0,16,0],40,None),
             ('joinery',[-.84,.48,-1],[2,3,0],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<5)&(z>-4)&(z<5)&(y<5)&(y>-.21)&(roles!="ishi")
        if i==2:
            return (abs(x)<20)&(z>-3)&(z<1)&(roles!='stream')
        if i==3:
            keep = (abs(z)<3)&(abs(x-2)<1.6)&np.isin(roles,['hub','pin','cam','shoe'])
            tri[roles=='pin'] += [0,0,-1.1]
            tri[roles=='cam'] += [1.2,0,0]
            tri[roles=='shoe'] += [0,.54,0]
            return keep
        return np.ones(len(x),bool)
    compare('fukui_kami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
