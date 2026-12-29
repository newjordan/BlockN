"""python -m scripts.kagawa_seri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kagawa_seri import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    platforms = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='seri':
                platforms.append([])
            if platforms and role not in ('jaw','gate','kusabi'):
                platforms[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,24,193)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        for j,group in enumerate(platforms):
            name = f'seri-{j}'
            u = np.clip((np.minimum(t,24-t)-2*(j//3)-j%3)/3,0,1)
            dy = -4*np.sin(u*np.pi/2)**2
            children = [ids[i] for i in group]
            moved = set(children)
            roots[:] = [j for j in roots if j not in moved]
            roots.append(len(nodes))
            out = accessor(np.column_stack([t*0,dy,t*0]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(name=name,children=children))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='53534a',jaw='ae5925',gate='e89148',kusabi='56251a',seri='ffaf38',slide='bf7137',sill='56251a',rail='311d19',stile='311d19',
                  gold='ffba37',red='d02c19',plum='671a3c',pine='13534b',river='147c99',foam='95cdcd',
                  indigo='304875',snow='fff3de',sun='e23619',rose='ef9376',night='342654',tatami='c9ae70',
                  robe='b11c44',obi='ecae30',hair='211928',face='ffebca',kawara='394862',apronbase='772b1b')
    path = OUT/'kagawa_seri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.53,-1],[0,10,-3],93,None),
             ('interior',[.26,.5,-1],[0,6,2],44,None),
             ('section',[1,.08,-.03],[0,9,0],76,None),
             ('joinery',[.69,.55,-1],[1.1,1.25, .8],4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<26)&(z>-18)&(y<14.5)
        if i==2:
            moving = np.isin(roles,['seri','slide','robe','obi','face','hair']) & (abs(x)<2)&(z<2)
            tri[moving,:,1] -= np.where(z[moving]<-6,4,2)[:,None]
            return (x<0)&(x>-9)
        if i==3:
            keep = (x>0)&(x<2)&(z>0)&(z<2)&np.isin(roles,['jaw','gate','kusabi'])
            tri[roles=='gate'] += [0,0,-.63]
            tri[roles=='kusabi'] += [0,1.04,-.33]
            return keep
        return np.ones(len(x),bool)
    compare('kagawa_seri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
