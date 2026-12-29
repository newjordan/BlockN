"""python -m scripts.yamagata_hana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yamagata_hana import members, STEP, N
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='eye':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream,emission={'amber':[1,.42,.08]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Hanagasa travelling bloom'
        time = np.linspace(0,16,385)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==N
        for i,group in enumerate(groups):
            a = STEP*(i+.5)
            pivot = np.array([3*np.cos(a),12,3*np.sin(a)])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            theta = .12*(1+np.cos(time*np.pi/8-3*a))
            q = np.column_stack([-np.sin(a)*np.sin(theta),time*0,np.cos(a)*np.sin(theta),np.cos(theta)])
            out = accessor(q,'VEC4')
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist(),rotation=q[0].tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(king='a62f18',table='e4a251',red='df381c',gold='ffc249',kusabi='00b99e',amber='ffba30',
                  ink='182641',seat='188079',pink='ff8292',safflower='e32545',pollen='ffee8a',jaw='186783')
    path = OUT/'yamagata_hana.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,1.55,-1],[0,10,0],72,None),
             ('interior',[.36,.27,-1],[0,9,8],40,(2,0)),
             ('section',[0,0,-1],[15,10,0],41,(2,0)),
             ('joinery',[.7,.56,-1],[0,12,0],7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==2:
            return abs(z)<5
        if i==3:
            tri[roles=='table'] += [0,2.6,0]
            tri[roles=='kusabi'] += [2,0,-.8]
            return np.isin(roles,['king','table','kusabi'])
        return y>-2
    compare('yamagata_hana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
