"""python -m scripts.awa_fusuma_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_fusuma import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    panels = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='rail' and m.bounds[0,1]<4:
                panels.append([])
            if panels and role not in ('bed','lip','drift'):
                panels[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,24,193)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        for j,group in enumerate(panels):
            name = f'scene-{j}'
            u = np.clip((np.minimum(t,24-t)-4*(j//2))/3,0,1)
            dx = (2*(j%2)-1)*11.9*np.sin(u*np.pi/2)**2
            children = [ids[i] for i in group]
            moved = set(children)
            roots[:] = [j for j in roots if j not in moved]
            roots.append(len(nodes))
            out = accessor(np.column_stack([dx,t*0,t*0]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(name=name,children=children))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='53534a',bed='ae5925',lip='e89148',drift='56251a',rail='311d19',stile='311d19',
                  gold='ffba37',red='d02c19',plum='671a3c',pine='13534b',river='147c99',foam='95cdcd',
                  indigo='304875',snow='fff3de',sun='e23619',rose='ef9376',night='342654',tatami='c9ae70',
                  robe='b11c44',obi='ecae30',hair='211928',face='ffebca',kawara='394862',apronbase='772b1b')
    path = OUT/'awa_fusuma.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.28,.54,-1],[0,10,-10],111,None),
             ('interior',[.08,.11,-1],[0,6.4,1],32,None),
             ('section',[1,.06,-.02],[0,10,0],37,None),
             ('joinery',[.67,.78,-1],[2,3.8,2],5.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return ((abs(x)<17)&(z>-6)&(y<12)&(y>2.79))|(roles=="apronbase")
        if i==2:
            return (x<0)&(abs(z)<13)&(x>-27)&(roles!='court')
        if i==3:
            keep = (x>0)&(x<4)&(abs(z-2)<.55)&(y<4)&np.isin(roles,['bed','lip','drift'])
            tri[roles=='lip'] += [0,.52,-.33]
            tri[roles=='drift'] += [0,1.3,-.33]
            return keep
        return np.ones(len(x),bool)
    compare('awa_fusuma',tri,rgb,views,filters)


if __name__=='__main__':
    main()
