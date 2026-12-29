"""python -m scripts.hakata_hoshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakata_hoshi import members, RADIUS, FLEET
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    boats = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='keel':
                boats.append([[],[]])
                group = 0
            if role=='shaft':
                group = 1
            if boats:
                boats[-1][group].append(i)
            yield role,m
    export(path,stream,emission={'star':[1,.65,.13],'paper':[.76,.14,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,36,865)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = {ids[n] for boat in boats for part in boat for n in part}
        roots[:] = [n for n in roots if n not in moved]
        def spin(name,children,turns,p):
            index = len(nodes)
            nodes.append(dict(name=name,children=children,translation=p.tolist()))
            half = turns*np.pi*t/36
            out = accessor(np.column_stack([0*t,np.sin(half),0*t,np.cos(half)]),'VEC4')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=index,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            return index
        fleet = []
        for i,(base,rotor) in enumerate(boats):
            angle = i*2*np.pi/FLEET
            p = RADIUS*np.array([np.cos(angle),0,-np.sin(angle)])
            nodes.append(dict(children=[ids[n] for n in rotor],translation=(-p).tolist()))
            drum = spin(f'drum-{i}',[len(nodes)-1],(-1)**i*5,p)
            fleet.append(len(nodes))
            nodes.append(dict(name=f'ship-{i}',children=[ids[n] for n in base]+[drum]))
        roots.append(spin('Orbit',fleet,1,np.zeros(3)))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='237c90',isle='736054',jaw='be6932',shaft='334564',pin='ffb121',collar='459098',
                  star='fff59b',paper='ff6127',red='af241a',gold='ffab15',post='802913')
    path = OUT/'hakata_hoshi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.72,-1],[0,12,0],102,None),
             ('interior',[.45,.6,-1],[0,5,2],39,None),
             ('section',[0,.04,-1],[0,25,0],59,None),
             ('joinery',[.57,.59,-1],[39,4.45,0],6.8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<15)&((z>-6)|(roles=='board'))&(z<15)&(y<8.99)&(y>1)&(roles!='kawara')
        if i==2:
            return (abs(z)<4.9)&(abs(x)<20)&(roles!='water')
        if i==3:
            keep = (x>36)&(abs(z)<2)&np.isin(roles,['shaft','collar','jaw','pin'])&(y<7)
            tri[(roles=='jaw')&(z<0)] -= [0,0,1.5]
            tri[roles=='pin'] += [0,0,1.85]
            return keep
        return np.ones(len(x),bool)
    compare('hakata_hoshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
