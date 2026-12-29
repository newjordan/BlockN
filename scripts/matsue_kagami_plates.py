"""python -m scripts.matsue_kagami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_kagami import members, SITES, H, D, P
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = {}
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('wheel','arbor','dog','roller','journal','rack','stile','moon','rib','rim'):
                x = m.bounds[:,0].mean()
                bay = np.argmin(abs(np.array(SITES)-x)).item()
                side = 0 if r in ('rack','stile','moon','rib','rim') else (1 if x>SITES[bay] else -1)
                groups.setdefault((bay,side),[]).append(i)
            yield r,m
    export(path,stream,emission={'moon':[.8,.48,.13]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Five moons over Shinji'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,((bay,s),g) in enumerate(groups.items()):
            lift = 6*P*np.sin(np.pi*np.clip((t-2*bay)/16,0,1))**2
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            parent = dict(name=f'moon_{bay}_{s}',children=children)
            if s:
                x = SITES[bay]+s*D
                nodes.append(dict(children=children,translation=[-x,-H,0]))
                parent.update(children=[len(nodes)-1],translation=[x,H,0])
                target = 'rotation'
                angle = -s*lift/2
                out = accessor(np.column_stack([zero,zero,np.sin(angle),np.cos(angle)]),'VEC4')
            else:
                target = 'translation'
                out = accessor(np.column_stack([zero,lift,zero]),'VEC3')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='276073',moon='ffdf89',rim='faac36',rack='b45d26',dog='f23a13',
                  wheel='dc9c55',roller='ffe098',journal='614332',arbor='862520',guide='33212c',
                  paper='ffc376',mat='ded5a2',seat='b4362a',coffer='2c524f',boss='ffc457',
                  standard='ae3825',post='ab3421',spire='ffbd48',bearing='344353')
    path = OUT/'matsue_kagami.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.41,-1],[0,9,11],99,None),
             ('interior',[.65,.38,-1],[0,3,8],14,None),
             ('section',[-1,.01,.01],[0,10,16],52,None),
             ('joinery',[-.48,.32,-1],[D+.4,H,0],5.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)&(z>3)&(z<13)&(y<6.6)
        if i==2:
            return (x>4.55)&(x<7.7) | np.isin(roles,['lake','board','deck','ridge','keta'])
        if i==3:
            keep = (abs(x-D)<1.6)&(abs(y-H)<1.964)&np.isin(roles,['wheel','arbor','dog','roller','journal','rack'])
            tri[(roles=='wheel')&(z<0)] += [2.1,.45,-1.25]
            tri[(roles=='journal')&(z<0)] += [0,0,-.62]
            return keep
        return np.ones(len(x),bool)
    compare('matsue_kagami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
