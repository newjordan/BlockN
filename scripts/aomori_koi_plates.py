"""python -m scripts.aomori_koi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_koi import members, BAYS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='spine':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    COLORS.update(spine='b95221',arbor='ffbf69',tusk='00ac98',brass='e29828',ink='19162e',
                  vermilion='ff4025',sun='ffbc29',ivory='fff3bf',cyan='14bfce',seat='235284')
    export(path,stream,emission={'sun':[1,.45,.03],'vermilion':[.84,.04,.01],
                                'cyan':[.01,.55,.64],'ivory':[.7,.62,.38]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Upstream'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,x in enumerate(BAYS):
            a = .2*np.sin(t*np.pi/24)**2*np.sin(t*np.pi/3-i*np.pi/3)
            out = accessor(np.column_stack([0*t,0*t,np.sin(a),np.cos(a)]),'VEC4')
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            children = [ids[n] for n in groups[i]]
            moved.update(children)
            p = [x,5,0]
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
    path = OUT/'aomori_koi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.35,-1],[0,8,3],117,None),
             ('interior',[.4,.18,-1],[0,8,0],22,(2,0)),
             ('section',[-1,.012,.01],[0,10,4],41,(0,0)),
             ('joinery',[.83,.48,-1],[0,5.7,0],9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>-3)
        if i==2:
            return abs(x)<10
        if i==3:
            keep = (abs(x)<6)&np.isin(roles,['spine','arbor','tusk'])
            tri[roles=='spine'] += [-2,0,0]
            tri[roles=='tusk'] += [2,1,0]
            return keep
        return y>-3
    compare('aomori_koi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
