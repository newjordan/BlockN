"""python -m scripts.toyama_kurobe_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_kurobe import START, RAMP, PITCH, TURN, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups, wheel = [], []
    def stream():
        car = []
        for i,(r,m) in enumerate(members()):
            if len(groups)==2:
                wheel.append(i)
            elif r=='rope':
                groups.append((car,i))
                car = []
            elif car or r=='skid':
                car.append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.46,.07]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Kurobe crossing'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        def channel(parent,key,data):
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,'VEC4' if key=='rotation' else 'VEC3'),interpolation='LINEAR'))
            nodes.append(parent)
        for i,(car,rope) in enumerate(groups):
            moved.update(ids[j] for j in car+[rope])
            delta = (-1)**i*114*(1-np.cos(np.pi*t/24))
            channel(dict(name=f'kago{i}',children=[ids[j] for j in car]),'translation',delta[:,None]*RAMP[:3,2])
            # Undo world pitch before scaling the free run about its upper tangent.
            pivot = RAMP[:3,2]*TURN
            q = [np.sin(PITCH/2),0,0,np.cos(PITCH/2)]
            nodes.append(dict(children=[ids[rope]],translation=[0,0,-TURN],rotation=[-q[0],0,0,q[3]]))
            scale = np.ones((len(t),3))
            scale[:,2] -= delta/((TURN-.2)-START[i])
            channel(dict(name=f'run{i}',children=[len(nodes)-1],translation=pivot.tolist(),rotation=q),'scale',scale)
        children = [ids[j] for j in wheel]
        moved.update(children)
        nodes.append(dict(children=children,translation=(-pivot).tolist()))
        # Left car advances along +Z at the negative X tangent.
        half = -delta/10
        quat = np.column_stack([np.sin(half)[:,None]*RAMP[:3,1],np.cos(half)])
        channel(dict(name='sheave',children=[len(nodes)-1],translation=pivot.tolist()),'rotation',quat)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='bd3724',cap='293545',gold='efab36',seat='236877',snow='e2f3ff',
                  amber='ffac32',wedge='146877',inlay='ffbe28',pier='da8846',rope='ffce67',spoke='e8aa32')
    path = OUT/'toyama_kurobe.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.5,-.82],[0,39,120],234,None),
             ('interior',[.75,.77,-1],[-5,8,11],10,None),
             ('section',[.03,.1,-1],[0,3,12],47,None),
             ('joinery',[1,.68,-1],[8.4,0,12],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x<-2.6)&(x>-7.4)&(abs(z-11)<4)&(y>4)&(y<9.95)&(roles!="sleeper")&~np.isin(roles,['amber','lath'])
        if i==2:
            return abs(z-12)<2.9
        if i==3:
            keep = (abs(z-12)<1)&(abs(y)<2.5)&np.isin(roles,['pier','nuki','inlay','wedge'])
            tri[roles=='inlay'] += [0,0,1.15]
            tri[roles=='wedge'] -= [0,0,1.15]
            tri[roles=='pier'] += [0,1,0]
            return keep
        return y>-100
    compare('toyama_kurobe',tri,rgb,views,filters)


if __name__=='__main__':
    main()
