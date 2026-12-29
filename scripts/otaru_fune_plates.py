"""python -m scripts.otaru_fune_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otaru_fune import members, AXES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='race':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[.8,.35,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Ship to quay'
        time = np.linspace(0,12,289)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        def drive(kind,values):
            out = accessor(values,'VEC4' if kind=='rotation' else 'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        for i,(axis,group) in enumerate(zip(AXES,groups,strict=True)):
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (np.array(mat[12:15])-axis).tolist()
            # Last 16 meshes share the hook; scale the fall about its upper eye.
            line = nodes[children[-17]]['matrix']
            line[13] -= 8
            phase = (time/12)**(1+.08*i)
            def ease(start):
                return .5-.5*np.cos(np.pi*np.clip((phase-start)*8,0,1))
            lift = 8*(ease(0)-ease(.375)+ease(.5)-ease(.875))
            theta = -np.pi/4*(ease(.125)-ease(.625))
            zero = time*0
            drive('scale',np.column_stack([zero+1,1-lift/10,zero+1]))
            rope = len(nodes)
            nodes.append(dict(children=[children[-17]],translation=[0,8,0]))
            drive('translation',np.column_stack([zero,lift,zero]))
            hook = len(nodes)
            nodes.append(dict(children=children[-16:]))
            drive('rotation',np.column_stack([zero,np.sin(theta),zero,np.cos(theta)]))
            roots.append(len(nodes))
            nodes.append(dict(children=children[:-17]+[rope,hook],translation=axis))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='b3341c',amber='ffb437',snow='e6eef2',sea='297387',hull='49271a',
                  deck='ca8a4a',pier='a26a3f',race='149482',table='dd9050',pile='985025',
                  pivot='384661',king='ab3021',boom='eda447',web='c77c36',gold='ffbf27',
                  sail='fff7db',sun='c42c19',cargo='efad46',rail='b83418',strap='223745')
    path = OUT/'otaru_fune.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.45,-1],[0,10,3],124,None),
             ('interior',[-.45,.35,-1],[-13,5,15],22,(2,9.5)),
             ('section',[-1,0,0],[-13,13,5],46,(0,-13)),
             ('joinery',[.5,.65,-1],[-13,6,0],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x+13)<10)&(z>7)&(y<11.7)&~np.isin(roles,['snow','taruki','fascia'])
        if i==2:
            return (abs(x+13)<12)&(roles!='sea')
        if i==3:
            tri[roles=='kusabi'] += [2,0,0]
            tri[roles=='race'] += [0,.65,0]
            return (abs(x+13)<2)&np.isin(roles,['race','pivot','table','kusabi','pile'])
        return y>-4
    compare('otaru_fune',tri,rgb,views,filters)


if __name__=='__main__':
    main()
