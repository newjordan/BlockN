"""python -m scripts.hida_kinu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_kinu import members, CENTRES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        group = None
        for i,(role,m) in enumerate(members()):
            if role=='stand':
                group = None
            if role=='shaft':
                group = []
                groups.append(group)
            if group is not None:
                group.append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        anim['name'] = 'Skein'
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for group in groups for i in group}
        roots[:] = [i for i in roots if i not in moved]
        for i,group in enumerate(groups):
            p = CENTRES[i]
            a = (-1)**(i//6)*(2+i%3)*(t*np.pi/24-.14*np.sin(t*np.pi/12))
            data = [0*t,0*t,np.sin(a),np.cos(a)]
            mode = 'rotation'
            nodes.append(dict(children=[ids[j] for j in group],translation=(-np.array(p)).tolist()))
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=mode)))
            nodes.append(dict(children=[len(nodes)-1],translation=p))
            out = accessor(np.column_stack(data),'VEC'+str(len(data)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='9d6538',reed='ad7847',bearing='b75227',boss='c56728',key='ffd031',
                  crest='fff2bb',silk='fff2bb',madder='b22419',paper='fff2ce',indigo='20365c',spoke='cc8536')
    path = OUT/'hida_kinu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.38,-1],[0,11,0],84,None),
             ('interior',[.58,.6,-1],[0,3,-13],29,None),
             ('section',[0,.05,-1],[0,13,0],71,None),
             ('joinery',[.65,.58,-1],[6,3.5,-15],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<11.9)&(z<-6)&(z>-20)&(y<7)&~np.isin(roles,['indigo','crest','straw','reed','apron'])
        if i==2:
            return (z>-1)&(z<6)&(roles!='apron')
        if i==3:
            keep = (abs(x-6)<1)&(abs(z+15)<2)&np.isin(roles,['shaft','boss','key'])
            tri[roles=='boss'] += [0,1.1,0]
            tri[roles=='key'] += [1.7,1.1,0]
            return keep
        return np.ones(len(x),bool)
    compare('hida_kinu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
