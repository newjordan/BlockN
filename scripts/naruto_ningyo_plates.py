"""python -m scripts.naruto_ningyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.naruto_ningyo import BAYS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='hub':
                groups.append([[]])
            if r=='eye' and m.centroid[2]<0:
                groups[-1].append([])
            if groups:
                groups[-1][-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.47,.08]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Strait tide'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(x,group) in enumerate(zip(BAYS,groups,strict=True)):
            a = .18*np.sin(t*np.pi/3)*np.cos(i*np.pi*2/5+t*np.pi/6)
            for dx,g in zip((0,-5,5),group,strict=True):
                children = [ids[n] for n in g]
                moved.update(children)
                nodes.append(dict(children=children,translation=[-x-dx,-10,0]))
                parent = dict(children=[len(nodes)-1],translation=[dx,0,0] if dx else [x,10,0])
                if not dx:
                    beam = parent
                    roots.append(len(nodes))
                else:
                    beam['children'].append(len(nodes))
                out = accessor(np.column_stack([0*t,0*t,np.sin(-a if dx else a),np.cos(a)]),'VEC4')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hub='de8840',rocker='ffc569',peg='158581',mat='ecd894',seat='346071',gold='ffb930',
                  red='c7301e',mask='fff6dd',amber='ffbf34',jade='189786',indigo='214280',ink='241920',sea='287387')
    path = OUT/'naruto_ningyo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,1,-1],[0,3,-19],116,None),
             ('interior',[.32,.55,-1],[0,7,0],18,None),
             ('section',[1,.05,.01],[0,6,-44.8],19,None),
             ('joinery',[.65,.58,-1],[0,10,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)&(z>-6)&(y<15)
        if i==2:
            return (abs(x)<3.6)&(z<-36)&(x<.2)
        if i==3:
            keep = (abs(x)<6.1)&np.isin(roles,['hub','peg','rocker','shaft','bearing'])
            tri[roles=='peg'] += [0,1.9,0]
            tri[roles=='rocker'] += [0,-1.65,0]
            tri[roles=='rocker',:,0] = tri[roles=='rocker',:,0].clip(-2,2)
            return keep
        return y>-3.1
    compare('naruto_ningyo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
