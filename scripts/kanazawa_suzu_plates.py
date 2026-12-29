"""python -m scripts.kanazawa_suzu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_suzu import members, SITES, COUNT, pivot
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='cord':
                groups.append([])
            if role in ('cord','knot','lamp','red','gold') and len(groups[-1])<19:
                groups[-1].append(i)
            yield role,m
    COLORS.update(mast='b26937',west='ec9b30',east='159290',key='e43115',pond='20516a',
                  red='c12e19',gold='ffc844',snow='effaff',pine='135445',cord='ffdf93',
                  knot='db6934',lamp='ffefad')
    export(path,stream,emission={'lamp':[1,.54,.12]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Snow bell canon'
        t = np.linspace(0,12,289)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for j,group in enumerate(groups):
            b,i = divmod(j,COUNT)
            a = 2*np.pi*i/COUNT
            center = np.array(pivot(*SITES[b],i))
            children = [ids[k] for k in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-center).tolist()
            half = .035*np.sin(t*np.pi/6)*np.cos(t*np.pi/6-a-b*np.pi/3)
            q = np.column_stack([-np.sin(a)*np.sin(half),0*t,np.cos(a)*np.sin(half),np.cos(half)])
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            roots.append(len(nodes))
            nodes.append(dict(translation=center.tolist(),children=children))
        roots[:] = [n for n in roots if n not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'kanazawa_suzu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.63,-1],[0,6,0],101,None),
             ('interior',[.42,.23,-1],[34,4,-20],14,None),
             ('section',[0,.03,-1],[0,9,0],24,None),
             ('joinery',[.65,.61,-1],[0,18,0],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (z>-24.4)&(x<38.4)&(y<9)
        if i==2:
            return (z>-.6)&(z<10)&(abs(x)<11)
        if i==3:
            keep = (abs(z)<2)&(abs(x)<2)&np.isin(roles,['mast','west','east','key'])
            tri[roles=='west'] -= [.93,0,0]
            tri[roles=='east'] += [.93,0,0]
            tri[roles=='key'] += [1.45,0,0]
            return keep
        return y>-2
    compare('kanazawa_suzu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
