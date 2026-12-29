"""python -m scripts.kurashiki_ai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kurashiki_ai import members, STATIONS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        prev = None
        for i,(r,m) in enumerate(members()):
            if r in ('drum','batten') or r=='line' and prev!='line':
                groups.append([])
            if groups:
                groups[-1].append(i)
            prev = r
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Indigo wave'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,indices in enumerate(groups):
            j,k = divmod(i,3)
            x,z = STATIONS[j]
            h = 3.5*(1-np.cos(t*np.pi/12+j*2*np.pi/9))
            zero = t*0
            path,data = [('rotation',[-np.sin(h),zero,zero,np.cos(h)]),
                         ('scale',[zero+1,1-h/8,zero+1]),('translation',[zero,h,zero])][k]
            out = accessor(np.column_stack(data),'VEC'+str(len(data)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            children = [ids[n] for n in indices]
            moved.update(children)
            p = [x,15,z] if k!=2 else [0,0,0]
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (np.array(mat[12:15])-p).tolist()
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=path)))
            parent = dict(children=children,translation=p)
            parent[path] = [float(v[0]) for v in data]
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pillar='d08238',ai='142776',sky='229dc3',gold='ffbd38',red='bb3620',
                  line='ffca73',drum='ca8042',vat='95401d',outer='af6134',kusabi='00aa96')
    path = OUT/'kurashiki_ai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.51,-1],[0,12,0],116,None),
             ('interior',[-.38,.23,-1],[0,14,4],38,(2,-2)),
             ('section',[0,.01,-1],[0,14,0],36,(2,-1)),
             ('joinery',[.52,.44,-1],[4,17.5,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z>-2)&(z<21)&(roles!="ridge")
        if i==2:
            return (tri[:,:,2].max(1)>-1)&(tri[:,:,2].min(1)<2)&(abs(x)<12)
        if i==3:
            keep = (abs(z)<1)&(x>0)&np.isin(roles,['pillar','nuki','kusabi'])
            tri[roles=='pillar'] += [1.9,0,0]
            tri[roles=='kusabi'] -= [0,0,1.7]
            return keep
        return y>-2
    compare('kurashiki_ai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
