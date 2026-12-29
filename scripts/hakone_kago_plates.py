"""python -m scripts.hakone_kago_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakone_kago import START, RAMP, PITCH, members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        car = []
        for i,(r,m) in enumerate(members()):
            if r=='rope':
                groups.append((car,i))
                car = []
            elif car or r=='skid':
                car.append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.46,.07]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Reciprocal pilgrimage'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        def channel(parent,key,data):
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,'VEC3'),interpolation='LINEAR'))
            nodes.append(parent)
        for i,(car,rope) in enumerate(groups):
            moved.update(ids[j] for j in car+[rope])
            delta = (-1)**i*49*(1-np.cos(np.pi*t/24))
            channel(dict(name=f'kago{i}',children=[ids[j] for j in car]),'translation',delta[:,None]*RAMP[:3,2])
            # Undo world pitch before scaling the free run about its upper tangent.
            pivot = RAMP[:3,2]*124
            q = [np.sin(PITCH/2),0,0,np.cos(PITCH/2)]
            nodes.append(dict(children=[ids[rope]],translation=[0,0,-124],rotation=[-q[0],0,0,q[3]]))
            scale = np.ones((len(t),3))
            scale[:,2] -= delta/(123.8-START[i])
            channel(dict(name=f'run{i}',children=[len(nodes)-1],translation=pivot.tolist(),rotation=q),'scale',scale)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='cc3822',cap='212934',gold='efab36',mat='eed99c',seat='376677',paper='fff1ce',
                  amber='ffac32',key='146877',toe='de9251',heel='ac4921',rope='ffce67',bank='586349')
    path = OUT/'hakone_kago.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.72,.53,-1],[0,29,60],127,None),
             ('interior',[-.6,.75,-1],[15,2,6],19,None),
             ('section',[.02,.08,-1],[0,6,12],46,None),
             ('joinery',[.9,.75,-1],[4,2.5,6],4.9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>8.6)&(roles!='bank')&(z<12)&(y<5.8)&(y>-.3)
        if i==2:
            return (abs(z-12)<3.3)&(y>1)
        if i==3:
            keep = (abs(x-4)<.4)&(abs(z-6)<4)&np.isin(roles,['toe','heel','key'])
            tri[roles=='key'] += [1,0,0]
            tri[roles=='heel'] += [0,.76,0]
            return keep
        return y>=-3
    compare('hakone_kago',tri,rgb,views,filters)


if __name__=='__main__':
    main()
