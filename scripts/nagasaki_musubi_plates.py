"""python -m scripts.nagasaki_musubi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_musubi import members, track
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='wand':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'fire':[1,.15,.01],'amber':[.7,.32,.04]})

    def populate(doc,nodes,ids,anim,accessor):
        phase = np.linspace(0,1,1441)
        clock = accessor(60*phase[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,group in enumerate(groups):
            children = [ids[n] for n in group]
            moved.update(children)
            p,a = track(i,phase)
            half = (np.unwrap(a)-a[0])/2
            zero = phase*0
            q = np.column_stack([zero,np.sin(half),zero,np.cos(half)])
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (np.array(mat[12:15])-p[0]).tolist()
            for kind,data in [('translation',p),('rotation',q)]:
                out = accessor(data,'VEC4' if kind=='rotation' else 'VEC3')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p[0].tolist()))
        roots[:] = [n for n in roots if n not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='17576c',rail='ed421c',newel='a72214',plank='dd9959',jade='00a692',
                  scarlet='c51d17',fin='ff8c15',gold='ffd244',fire='ff6328',silk='c92813',
                  jaw='d63216',eye='fef9dc',pupil='101523',fang='ffffff',horn='ffe99b',
                  fork='ba602c',capbeam='208476',amber='ffae33',post='ad2e19',arch='ec3222',
                  hanger='e08e33',web='e09e48',kawara='394864',kusabi='ffba29')
    path = OUT/'nagasaki_musubi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.94,-1],[0,7,0],128,None),
             ('interior',[-.45,.35,-1],[33,5,0],22,(2,-5.5)),
             ('section',[0,0,-1],[0,11,0],29,(2,-2)),
             ('joinery',[.4,.52,-1],[0,3.55,0],10,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-33)<11)&(abs(z)<8)&(y<11.7)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (abs(x)<17)&(abs(z)<17)&(roles!='sea')
        if i==3:
            tri[roles=='kusabi'] += [-1,0,-1.3]
            tri[roles=='capbeam'] += [0,1,0]
            return (abs(x)<4)&(abs(z)<4)&np.isin(roles,['fork','kusabi','capbeam'])
        return y>-4
    compare('nagasaki_musubi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
