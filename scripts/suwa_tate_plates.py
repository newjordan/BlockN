"""python -m scripts.suwa_tate_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suwa_tate import members, poses
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('fir','rooteye'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Four corners rise'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==12
        for i,g in enumerate(groups):
            p,a = list(poses(i//3,t))[i%3]
            children = [ids[n] for n in g]
            moved.update(children)
            nodes.append(dict(children=children,translation=(-p[0]).tolist()))
            parent = dict(name=f'frame{i}',children=[len(nodes)-1],translation=p[0].tolist())
            half = (a-a[0])/2
            q = np.column_stack([np.sin(half),0*t,0*t,np.cos(half)])
            roots.append(len(nodes))
            for target,data,kind in [('rotation',q,'VEC4'),('translation',p,'VEC3')]:
                if target=='translation' and i%3!=2:
                    continue
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
                anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='16627a',fir='d28642',bole='edb662',gold='ffbf24',straw='ae5924',
                  link='cf321c',eye='94331b',rooteye='94331b',rail='aa2716',lamp='ffbc43',
                  bearing='a35129',journal='2a8582',axle='542323',stop='ffaf1e',stool='723327',
                  mat='dcb761',seat='822620',paper='fff1c8',gilt='ffd269',column='af301a',altar='d13218',plinth='afa69b')
    path = OUT/'suwa_tate.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.72,-1],[0,11,0],105,None),
             ('interior',[.38,.65,-1],[0,8,1],34,None),
             ('section',[1,.04,-.08],[0,17,-8],88,None),
             ('joinery',[.55,.54,-1],[21,6.6,16],8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<17)&(z>-9)&(abs(z)<13)&((y<10)|np.isin(roles,['column','hashira']))&(y>4)
        if i==2:
            return (x<22.9)&(x>-.1)&(roles!='lake')
        if i==3:
            keep = (abs(x-21)<3)&(abs(z-16)<2)&(y<9)&np.isin(roles,['fir','bearing','journal','stop','stool','axle'])
            for role,d in [('bearing',1.1),('stool',1.1),('stop',1.85)]:
                mask = roles==role
                tri[mask,:,0] += d*np.sign(x[mask,None]-21)
            tri[roles=='fir'] += [0,2,0]
            return keep
        return np.ones(len(x),bool)
    compare('suwa_tate',tri,rgb,views,filters)


if __name__=='__main__':
    main()
