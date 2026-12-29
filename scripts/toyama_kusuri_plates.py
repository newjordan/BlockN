"""python -m scripts.toyama_kusuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_kusuri import members, AXES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='spindle':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[.8,.35,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Index and dispense'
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
            t = time-.2*i
            theta = np.pi/8*(1-np.cos(np.pi*np.clip(np.minimum(t,9-t)/3,0,1)))
            slide = .42*np.sin(np.pi*np.clip((t-3)/3,0,1))**2
            drive('translation',np.column_stack([slide,time*0,time*0]))
            drawer = len(nodes)
            nodes.append(dict(children=children[-4:]))
            drive('rotation',np.column_stack([time*0,np.sin(theta),time*0,np.cos(theta)]))
            roots.append(len(nodes))
            nodes.append(dict(children=children[:-4]+[drawer],translation=axis))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='b14522',bridge='e8ad5a',journal='146970',pin='12d5be',red='a62612',
                  amber='ffba34',lacquer='872914',case='ca8535',pull='cc8820',paper='ffe4a7',shelf='272334')
    path = OUT/'toyama_kusuri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.65,.51,-1],[0,9,0],80,None),
             ('interior',[.42,.23,-1],[0,4,0],15,(2,-5)),
             ('section',[1,0,0],[0,9,0],57,(0,0)),
             ('joinery',[.45,.6,-1],[1.4,6.4,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(z)<9)&(y<14)
        if i==2:
            return abs(x)<5
        if i==3:
            keep = (abs(x)<4)&(abs(z)<1)&np.isin(roles,['bridge','journal','pin','post','spindle'])
            tri[roles=='bridge'] += [0,1,0]
            tri[roles=='pin'] += [0,0,-1.1]
            return keep
        return y>-2
    compare('toyama_kusuri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
