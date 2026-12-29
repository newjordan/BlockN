"""python -m scripts.tokushima_ai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokushima_ai import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        group = None
        for i,(role,m) in enumerate(members()):
            if role=='bearing':
                group = None
            if role in ('shaft','rope','bale') and (role!='bale' or groups):
                group = []
                groups.append(group)
            if group is not None:
                group.append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        anim['name'] = 'Indigo'
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for group in groups for i in group}
        roots[:] = [i for i in roots if i not in moved]
        for i,group in enumerate(groups):
            h = 3*(1-np.cos(t*np.pi/12*(1+i//3)))
            a = h/1.5
            zero = 0*h
            mode,p,data = [('rotation',[-16+32*(i//3),13,0],[zero,zero,np.sin(a),np.cos(a)]),
                           ('scale',[0,13,0],[1+zero,1-h/9,1+zero]),
                           ('translation',[0,0,0],[zero,h,zero])][i%3]
            nodes.append(dict(children=[ids[j] for j in group],translation=(-np.array(p)).tolist()))
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=mode)))
            nodes.append(dict(children=[len(nodes)-1],translation=p))
            out = accessor(np.column_stack(data),'VEC'+str(len(data)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='247b89',quay='81746a',bearing='c87a38',tenon='993b20',pin='ffbb23',
                  bale='203b84',paper='fff2ce',gold='efac41',rim='b02b12',red='a02716',vat='a25421')
    path = OUT/'tokushima_ai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.47,-1],[0,9,14],101,None),
             ('interior',[.5,.65,-1],[0,4,18],29,None),
             ('section',[1,.07,-.12],[16,11,14],52,None),
             ('joinery',[.6,.5,-1],[16,12.6,-2],7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<8)&(z>8)&(z<29)&(y<6.99)&(y>1)&~((x>6)&(roles=='screen'))
        if i==2:
            return (x>9)&((x<17)|((z<6)&(x<21.2)))&(roles!='water')
        if i==3:
            keep = (x>14)&(z<0)&np.isin(roles,['bearing','pin','tenon'])
            tri[roles=='bearing'] += [0,1.2,0]
            tri[roles=='pin'] -= [0,0,1.8]
            return keep
        return np.ones(len(x),bool)
    compare('tokushima_ai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
