"""python -m scripts.nagasaki_uzushio_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_uzushio import members, STATIONS, lift
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path,source=members):
    groups = []
    def stream():
        for n,(role,m) in enumerate(source()):
            if role=='staff' or (role=='race' and not groups):
                groups.append([])
            if groups:
                groups[-1].append(n)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        time = np.linspace(0,24,577)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        parent = len(nodes)
        assert len(groups)==1+len(STATIONS)
        for j,group in enumerate(groups):
            children = [ids[n] for n in group]
            moved.update(children)
            zero = np.zeros_like(time)
            if j:
                nodes[parent]['children'].append(len(nodes))
                key = 'translation'
                values = np.column_stack([zero,lift(STATIONS[j-1],time),zero])
            else:
                roots.append(parent)
                key = 'rotation'
                a = np.pi*time/24
                values = np.column_stack([zero,np.sin(a),zero,np.cos(a)])
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(values,'VEC3' if j else 'VEC4'),interpolation='LINEAR'))
            nodes.append({'children':children,key:values[0].tolist()})
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffd059',fire='ff4021',sea='115570',jade='1fd4ab',ivory='fff4d6',ink='201833',
                  staff='d89555',lock='ffc125',socket='b03519',red='b32e18',court='d0ad85',lamp='ff8930',
                  seat='bb4122',taruki='de5028',kawara='22535a',ridge='162944',guide='107877',race='342637')
    path = OUT/'nagasaki_uzushio.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.56,-1],[0,13,0],106,None),
             ('interior',[.85,.22,-1],[-14,6,22],19,None),
             ('section',[1,0,0],[0,8,34],29,(0,0)),
             ('joinery',[.68,.54,-1],[0,5.35,26],3.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (np.hypot(x,z)>18)&(z>6)&(y<13.5)&(x<-4)&(roles!="court")
        if i==2:
            return (abs(x)<6)&(z>18)
        if i==3:
            keep = (abs(x)<1.1)&(abs(z-26)<1)&np.isin(roles,['staff','lock','socket'])
            tri[roles=='lock'] += [0,.35,-1]
            tri[roles=='socket'] += [0,1,0]
            return keep
        return y>-4
    compare('nagasaki_uzushio',tri,rgb,views,filters)


if __name__=='__main__':
    main()
