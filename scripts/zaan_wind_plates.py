"""python -m scripts.zaan_wind_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zaan_wind import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def mechanism(doc,nodes,ids,anim,accessor):
    anim['name'] = 'Wind court'
    time = np.linspace(0,8,193)
    clock = accessor(time[:,None],'SCALAR')
    zero = np.zeros_like(time)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def group(name,children,path,data,offset=None):
        index = len(nodes)
        nodes.append(dict(name=name,children=children,translation=offset or [0,0,0]))
        out = accessor(np.column_stack(data),'VEC4' if path=='rotation' else 'VEC3')
        anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=index,path=path)))
        anim['samplers'].append(dict(input=clock,output=out,interpolation='STEP'))
        return index
    def starts(role):
        return sorted(i for i,j in ids.items() if nodes[j]['name'].split('.')[1]==role)
    for n,(a,b,c,d) in enumerate(zip(*map(starts,['crown','wheel','slipper','jaw_start']),strict=True)):
        pivot = np.array(nodes[ids[b]]['matrix'][12:15])-[1.72,0,-.4]
        def span(lo,hi):
            children = [ids[i] for i in range(lo,hi)]
            for j in children:
                mat = nodes[j]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            moved.update(children)
            return children
        t = time*np.pi/2
        yaw = .28*np.sin(t/2)*(-1)**n
        dx,dy = 1.2*(np.cos(t)-1),1.2*np.sin(t)
        children = span(a,b)+[
            group('windshaft',span(b,c),'rotation',[zero,zero,np.sin(t/2),np.cos(t/2)]),
            group('shoe',span(c,d),'translation',[dx,dy,zero]),
            group('saw',span(d,d+23),'translation',[zero,dy,zero])]
        roots.append(group('yaw',children,'rotation',[zero,np.sin(yaw/2),zero,np.cos(yaw/2)],pivot.tolist()))
    roots[:] = [j for j in roots if j not in moved]


def build(path):
    export(path,members)
    rig(path,mechanism)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clap='196156',post='944626',wheel='bc4419',slipper='197876',peg='ffc335',
                  sail='ffe9b8',lath='844522',rung='db8634',guide='4d2323',lip='c78343',
                  cheek='974826',blade='9ab1c1',jaw_start='dc8936',jaw='dc8936',stile='b45e22',bearing='236474',
                  crown='b9431c',race='f1b94a',renji='fff3c9',stock='a22d17')
    path = OUT/'zaan_wind.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.32,.38,-1],[0,21,6],195,None),
             ('interior',[.48,.24,1],[0,28,0],20,None),
             ('section',[1,.04,-.13],[0,23,0],58,None),
             ('joinery',[.58,.5,1],[0,34,.7],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<7)&(y>18)&(z<1)&(z>-6)&(roles!='kawara')
        if i==2:
            return (x<.5)&(x>-15)&(abs(z)<13)
        if i==3:
            keep = (abs(x)<3)&np.isin(roles,['wheel','slipper','jaw_start','jaw','cheek','peg'])
            tri[roles=='peg'] += [0,0,.62]
            tri[roles=='slipper'] += [0,0,1.5]
            tri[roles=='jaw_start'] += [0,.55,.4]
            tri[roles=='jaw'] += [0,-.55,.4]
            return keep
        return np.ones(len(x),bool)
    compare('zaan_wind',tri,rgb,views,filters)


if __name__=='__main__':
    main()
