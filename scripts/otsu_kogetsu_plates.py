"""python -m scripts.otsu_kogetsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otsu_kogetsu import members, PIVOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role in ('shaft','keel'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Moon passage'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,g in enumerate(groups[:-1]):
            i,j = divmod(k,2)
            p,axis = list(PIVOTS[k]),[0,0,1]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'leaf-{i}-{j}',translation=p,children=[len(nodes)-1]))
            distance = abs(5*t-20-i*20)
            half = (1-2*j)*np.deg2rad(37)*np.clip((18-distance)/9,0,1)
            out = accessor(np.column_stack([np.sin(half)[:,None]*axis,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        children = [ids[n] for n in groups[-1]]
        moved.update(children)
        roots.append(len(nodes))
        nodes.append(dict(name='Moon barge',children=children))
        out = accessor(np.column_stack([0*t,0*t,5*t]),'VEC3')
        anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes)-1,path='translation')))
        anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='258499',bank='796958',shaft='334564',cotter='ffb121',heel='b63421',
                  mat='ffe4aa',moon='fff4ca',halo='ffb011',race='508895',
                  gold='ffbb11',red='c73721',lamp='ff5726')
    path = OUT/'otsu_kogetsu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.82,-1],[0,8,0],131,None),
             ('interior',[.22,.55,-1],[23,8,0],36,None),
             ('section',[0,.06,-1],[0,9,0],70,None),
             ('joinery',[.76,.52,-1],[-10,3.5,-2.1],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (roles!="bank")&(x>13)&(abs(z)<19)&(y<13.8)&(y>3.29)
        if i==2:
            return (abs(z)<3.6)&(roles!='water')&(roles!='bank')
        if i==3:
            keep = (x<0)&(abs(z)<4)&(z<0)&np.isin(roles,['heel','cotter','shaft','race'])
            tri[roles=='cotter'] += [0,1.48,0]
            tri[roles=='race'] -= [0,0,.65]
            return keep
        return np.ones(len(x),bool)
    compare('otsu_kogetsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
