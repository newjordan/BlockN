"""python -m scripts.chichibu_hoshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_hoshi import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    roofs,bolts = [],[]
    def stream():
        moving = False
        for i,(role,m) in enumerate(members()):
            if role=='axle':
                moving = False
            if role=='collar':
                moving = True
            if role=='bolt':
                bolts.append(i)
            elif moving and role!='mast':
                roofs.append(i)
            yield role,m
    export(path,stream,emission={'paper':[1,.55,.13],'sun':[1,.16,.03]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,16,129)
        phase = np.minimum(t,16-t)
        pull = 1.4*np.clip(np.minimum(phase,7-phase),0,1)
        rise = 3*np.sin(np.pi/2*np.clip((phase-1)/5,0,1))**2
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        for name,group,dx in [('roofs',roofs,t*0),('bolts',bolts,pull)]:
            children = [ids[i] for i in group]
            moved = set(children)
            roots[:] = [j for j in roots if j not in moved]
            roots.append(len(nodes))
            out = accessor(np.column_stack([dx,rise,t*0]),'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='translation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(dict(name=name,children=children))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='202638',paper='ffcb60',sun='ff5121',red='d53222',plum='a11b52',jade='18887a',
                  blue='21579e',gold='ffab25',ink='29212a',mast='cd8649',collar='a53e20',bolt='ffd653',
                  coffer='d09650',wheel='512f22',kawara='374c68')
    path = OUT/'chichibu_hoshi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.69,-1],[0,9,15],130,None),
             ('interior',[.68,.57,-1],[0,6,0],20,None),
             ('section',[.02,.02,-1],[0,10,0],23,None),
             ('joinery',[.8,.65,-1],[3.56,9.6,-4],5.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8)&(z>-5.5)&(y<13.4)&(roles!='street')
        if i==2:
            return (abs(x)<8)&(z>0)&(roles!='street')
        if i==3:
            keep = (x>1)&(x<6)&(z<0)&np.isin(roles,['mast','collar','bolt'])
            tri[roles=='bolt'] += [1.9,1.5,0]
            tri[roles=="collar"] += [0,1.5,0]
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_hoshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
