"""python -m scripts.kanazawa_tsuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_tsuri import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='heel':
                groups.append(([],[]))
            if groups:
                groups[-1][role=='stay'].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Winter rigging'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for k,(jaw,ropes) in enumerate(groups):
            delay = k*.65
            drop = 4*(np.cos(2*np.pi*np.clip((t-delay)/16,0,1))-1)
            for group,mode in [(jaw,'translation'),(ropes,'scale')]:
                children = [ids[n] for n in group]
                moved.update(children)
                node = dict(name=f'{mode}-{k}',children=children)
                values = np.column_stack([0*t,drop,0*t])
                if mode=='scale':
                    nodes.append(dict(children=children,translation=[0,-5,0]))
                    node.update(children=[len(nodes)-1],translation=[0,5,0])
                    values = 1+values/14
                roots.append(len(nodes))
                nodes.append(node)
                target = dict(node=len(nodes)-1,path=mode)
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=target))
                anim['samplers'].append(dict(input=clock,output=accessor(values,'VEC3'),interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(moon='fff0a2',ice='6493ac',snow='f9ffff',pine='116557',stay='ffcb69',lamp='ff5827',
                  red='bb3121',mast='75432c',heel='26648e',capjaw='c84022',drift='ffa720',gold='ffc139')
    path = OUT/'kanazawa_tsuri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.62,-1],[0,9,-39],114,None),
             ('interior',[.36,.49,-1],[0,3,0],17,None),
             ('section',[0,.03,-1],[0,11,-44],79,None),
             ('joinery',[.69,.8,-1],[12,19.6,-16],3.5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            keep = (abs(x)<9)&(z>-5)&(z<9)&(y<6)
            tri[keep,:,1] = np.minimum(tri[keep,:,1],6)
            return keep
        if i==2:
            return abs(z+44)<6.95
        if i==3:
            keep = (abs(x-12)<1)&(abs(z+16)<1)&np.isin(roles,['mast','heel','capjaw','drift'])
            tri[roles=='drift'] += [0,1.47,0]
            tri[roles=='capjaw'] += [0,.51,0]
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_tsuri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
