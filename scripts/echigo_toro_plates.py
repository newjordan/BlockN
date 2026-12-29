"""python -m scripts.echigo_toro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echigo_toro import STATIONS, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='sleeve':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.47,.08],'scarlet':[.8,.03,.01]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Climbing waves'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,g in enumerate(groups):
            h,z = STATIONS[i]
            children = [ids[n] for n in g]
            moved.update(children)
            angle = (-1)**i*np.pi*(2+i%3)*t/24
            nodes.append(dict(children=children,translation=[0,-h,-z]))
            parent = dict(name=f'drum{i}',children=[len(nodes)-1],translation=[0,h,z])
            out = accessor(np.column_stack([0*t,np.sin(angle),0*t,np.cos(angle)]),'VEC4')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='edf9ff',jamb='c44024',blade='eca954',pin='19747d',mat='ecd894',seat='346071',
                  red='c7301e',paper='ffdb98',amber='ffbf34',scarlet='ff4223',indigo='214280',wheel='b33314')
    path = OUT/'echigo_toro.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.67,.49,-1],[0,14,0],110,None),
             ('interior',[-.6,.8,-1],[9,1.7,-48],17,None),
             ('section',[.01,.04,-1],[0,9,-48],31,None),
             ('joinery',[.7,.65,-1],[3.6,5.5,-48],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>4.9)&(z<-42)&(y<5.1)&(roles!='taruki')&(y>-.2)
        if i==2:
            return (abs(z+48)<3.4)&(y>-.3)
        if i==3:
            keep = (x>0)&(abs(z+48)<1)&(y<8)&np.isin(roles,['jamb','pin','blade'])
            tri[roles=='pin'] += [0,0,-1.13]
            tri[roles=='blade'] += [-1.55,0,0]
            tri[roles=='jamb',:,1] = tri[roles=='jamb',:,1].clip(4.4,6.6)
            return keep
        return y>-.5
    compare('echigo_toro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
