"""python -m scripts.tottori_kaze_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tottori_kaze import members, AXES, HUB
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shaft':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[.8,.35,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Wind shifts down the ridge'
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
            for n in children[-55:]:
                mat = nodes[n]['matrix']
                mat[12:15] = (np.array(mat[12:15])-HUB).tolist()
            t = time*np.pi/6
            phi = (6+i)*t/2+.4*np.sin(t)
            theta = .55*(np.sin(t-.4*i)+np.sin(.4*i))
            drive('rotation',np.column_stack([np.sin(phi),time*0,time*0,np.cos(phi)]))
            wheel = len(nodes)
            nodes.append(dict(children=children[-55:],translation=HUB))
            drive('rotation',np.column_stack([time*0,np.sin(theta),time*0,np.cos(theta)]))
            roots.append(len(nodes))
            nodes.append(dict(children=children[:-55]+[wheel],translation=axis))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='a6301c',mast='c17332',seat='88502a',cheek='f0bc74',drift='0e9185',
                  amber='ffba34',wing='bc2513',silk='ffeacc',gold='ffb019',sun='c62016',
                  shaft='334054',rail='d34617',rim='e79732')
    path = OUT/'tottori_kaze.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.35,-1],[0,15,0],117,None),
             ('interior',[.42,.3,-1],[0,5,0],16,(2,-4)),
             ('section',[0,0,-1],[0,20,0],44,(2,0)),
             ('joinery',[.47,.65,-1],[0,36.6,0],3.8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    mast = tri[roles=='mast'].copy()
    def filters(i):
        if i==1:
            tri[roles=='mast',:,1] = np.minimum(tri[roles=='mast',:,1],11)
            return (abs(x)<7)&((y<11)|(roles=='mast'))&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            tri[roles=='mast'] = mast
            return abs(x)<9
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['seat','shaft','drift','cheek','collar','mast'])
            for s in (-1,1):
                tri[(roles=='cheek')&(s*x>0)] += [s*.56,.25,0]
                tri[(roles=='drift')&(s*x>0)] += [s*.56,1,0]
            return keep
        return y>-2
    compare('tottori_kaze',tri,rgb,views,filters)


if __name__=='__main__':
    main()
