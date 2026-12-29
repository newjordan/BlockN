"""python -m scripts.kiso_kago_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_kago import SITES, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('car','rope','hub'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Three counterbalanced ascents'
        time = np.linspace(0,36,865).astype(np.float32).astype(float)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==5*len(SITES)
        for i,group in enumerate(groups):
            j,k = divmod(i,5)
            phase = 2*np.pi*j/3
            d = 12*np.cos(phase+time*np.pi/18)
            dy = d-d[0]
            zero = time*0
            s = -1 if k<2 else 1
            children = [ids[n] for n in group]
            moved.update(children)
            parent = dict(children=children)
            if k in (0,2):
                target = 'translation'
                out = accessor(np.column_stack([zero,s*dy,zero]),'VEC3')
            else:
                pivot = np.array([SITES[j],34,0])
                parent['translation'] = pivot.tolist()
                for n in children:
                    mat = nodes[n]['matrix']
                    mat[12:15] = (mat[12:15]-pivot).tolist()
                if k==4:
                    target = 'rotation'
                    out = accessor(np.column_stack([zero,zero,np.sin(dy/5),np.cos(dy/5)]),'VEC4')
                else:
                    target = 'scale'
                    out = accessor(np.column_stack([zero+1,(16-s*d)/(16-s*d[0]),zero+1]),'VEC3')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stile='b72d1a',red='df381c',gold='ffc249',kusabi='00b99e',amber='ffba30',
                  ink='182641',rim='c33311',rope='f8cc6a',wrap='f8cc6a',car='de571a',seat='188079')
    path = OUT/'kiso_kago.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.32,-1],[0,21,1],75,None),
             ('interior',[.65,.46,-1],[2.5,9.4,0],6.6,(2,-1.5)),
             ('section',[0,0,-1],[-20,24,0],57,(2,0)),
             ('joinery',[-.8,.55,-1],[5.6,13.6,-2.6],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-2.5)<2.1)&(abs(z)<1.85)&(y<10.96)
        if i==2:
            return (abs(x+20)<9)&(abs(z)<6)
        if i==3:
            keep = (abs(x)<7)&(z<0)&np.isin(roles,['stile','kusabi','nuki'])
            tri[roles=='stile'] += [1.6,0,-.7]
            tri[roles=='kusabi'] += [0,1.32,0]
            return keep
        return y>-3
    compare('kiso_kago',tri,rgb,views,filters)


if __name__=='__main__':
    main()
