"""python -m scripts.takayama_sora_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_sora import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = {name:[] for name in ('dog','slide','catch','piston')}
    def stream():
        top = False
        for i,(role,m) in enumerate(members()):
            if role=='axle':
                top = False
            if role=='piston':
                top = True
            if top or role in groups:
                groups['piston' if top else role].append(i)
            yield role,m
    export(path,stream,emission={'paper':[1,.55,.13],'sun':[1,.16,.03]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,24,193)
        phase = np.minimum(t,24-t)
        def stroke(u,height):
            pull = -.61*np.clip(np.minimum(u,5-u),0,1)
            rise = height*np.sin(np.pi/2*np.clip((u-1)/3,0,1))**2
            return pull,rise
        p,a = stroke(phase,3)
        q,b = stroke(phase-6,4)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        for name,dy,dz in [('dog',t*0,p),('slide',a,t*0),('catch',a,q),('piston',a+b,t*0)]:
            group = groups[name]
            children = [ids[i] for i in group]
            moved = set(children)
            roots[:] = [j for j in roots if j not in moved]
            roots.append(len(nodes))
            out = accessor(np.column_stack([t*0,dy,dz]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(name=name,children=children))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='202638',paper='ffcb60',sun='ff5121',red='d53222',plum='a11b52',jade='18887a',
                  blue='21579e',gold='ffab25',ink='29212a',case='cd8649',slide='a53e20',dog='ffd653',catch='ffd653',piston='e5aa67',
                  coffer='d09650',wheel='512f22',kawara='374c68')
    path = OUT/'takayama_sora.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.42,-1],[0,12,10],108,None),
             ('interior',[.42,.24,-1],[0,16,0],14,None),
             ('section',[.02,.03,-1],[0,16,0],35,None),
             ('joinery',[.65,.45,-1],[0,8.5,-1],14,None)]
    x,y,z = tri.mean(1).T.copy()
    base = tri.copy()
    def filters(i):
        tri[:] = base
        if i==1:
            return (abs(x)<6)&(y>=12)&(y<20)&(z>-2)
        if i==3:
            tri[roles=='dog'] += [0,0,-2]
            tri[roles=='catch'] += [0,1,-2]
            tri[roles=='slide'] += [0,1,0]
            tri[roles=='piston'] += [0,2,0]
            return (abs(x)<5)&np.isin(roles,['case','slide','piston','dog','catch'])
        lift = 1
        tri[:,:,1] += (lift*np.where(np.isin(roles,['slide','catch']),3,np.where((y>=12)&(roles!='case')|(roles=='piston'),7,0)))[:,None]
        if i==2:
            return (abs(x)<7)&(z>0)&(roles!='street')
        return np.ones(len(x),bool)
    compare('takayama_sora',tri,rgb,views,filters)


if __name__=='__main__':
    main()
