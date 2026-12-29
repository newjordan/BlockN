"""python -m scripts.noto_kiriko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.noto_kiriko import members, BAYS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='lead':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    COLORS.update(lead='b95221',cross='ffbf69',peg='00ac98',pole='e29828',gold="ffca38",rib="922c18",ink='19162e',
                  vermilion='ff4025',sun='ffbc29',ivory='fff3bf',cyan='14bfce',seat='235284')
    export(path,stream,emission={'sun':[1,.45,.03],'vermilion':[.84,.04,.01],
                                'cyan':[.01,.55,.64],'ivory':[.7,.62,.38]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Shoulder relay'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,x in enumerate(BAYS):
            a = .11*np.sin(t*np.pi/24)**2*np.sin(t*np.pi/3-i*np.pi/3)
            out = accessor(np.column_stack([np.sin(a),0*t,0*t,np.cos(a)]),'VEC4')

            children = [ids[n] for n in groups[i]]
            moved.update(children)
            p = [x,1.9,0]
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (np.array(mat[12:15])-p).tolist()
            roots.append(len(nodes))
            march = np.column_stack([x+9*np.sin(t*np.pi/24)**2,1.9+1.8*a*a,0*t])
            for key,data in [("rotation",out),("translation",accessor(march,"VEC3"))]:
                anim["channels"].append(dict(sampler=len(anim["samplers"]),target=dict(node=len(nodes),path=key)))
                anim["samplers"].append(dict(input=clock,output=data,interpolation="LINEAR"))
            nodes.append(dict(children=children,translation=p))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'noto_kiriko.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.32,-1],[0,11,0],127,None),
             ('interior',[.4,.18,-1],[0,12,0],28,(2,0)),
             ('section',[-1,.012,.01],[0,12,0],33,(0,0)),
             ('joinery',[.83,.48,-1],[0,1.9,0],14,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)
        if i==2:
            return abs(x)<7
        if i==3:
            keep = (abs(x)<6.1)&np.isin(roles,["lead","pole","cross","peg"])
            tri[roles=="cross"] += [0,1.2,0]
            tri[roles=='peg'] += [0,2.5,0]
            return keep
        return y>-3
    compare('noto_kiriko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
