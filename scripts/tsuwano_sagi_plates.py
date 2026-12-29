"""python -m scripts.tsuwano_sagi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tsuwano_sagi import members, PIVOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='eye':
                groups.append([])
            if groups and len(groups[-1])<98:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Heron canon'
        t = np.linspace(0,12,289)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,g in enumerate(groups):
            i,j = divmod(k,2)
            p,axis = list(PIVOTS[k]),[0,0,1]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=[-v for v in p]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'wing-{i}-{j}',translation=p,children=[len(nodes)-1]))
            half = (2*j-1)*np.deg2rad(32)*np.sin(np.pi*np.clip((t-i*.5)/8,0,1))**2
            out = accessor(np.column_stack([np.sin(half)[:,None]*axis,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=k,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='258499',bank='796958',shaft='334564',peg='ffb121',cheek='b63421',
                  mat='ffe4aa',silk='fffffa',mist='acd7ed',ink='25304b',eye='f6b333',
                  gold='ffbb11',red='c73721',lamp='ff5726',paper='fff4d6')
    path = OUT/'tsuwano_sagi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.37,.56,-1],[0,9,9],113,None),
             ('interior',[.22,.55,-1],[18,6,0],28,None),
             ('section',[0,.06,-1],[0,8,0],61,None),
             ('joinery',[.76,.52,-1],[1.3,7.55,0],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>12)&(abs(z)<16)&(y<11.7)&(y>2.79)
        if i==2:
            return (abs(z)<3.6)&(roles!='water')&(roles!='bank')
        if i==3:
            keep = (x>0)&(abs(z)<2)&np.isin(roles,['cheek','peg','shaft','eye'])
            tri[roles=='peg'] += [1.36,0,0]
            tri[(roles=='cheek')&(z<0)] -= [0,0,.85]
            return keep
        return np.ones(len(x),bool)
    compare('tsuwano_sagi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
