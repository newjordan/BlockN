"""python -m scripts.uji_meguri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_meguri import members, BAYS, pivot
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    wheels = []
    def stream():
        active = False
        for i,(role,m) in enumerate(members()):
            if role=='axle':
                wheels.append([[]])
                active = True
            if role in ('ishi','hashira'):
                active = False
            if active:
                if role=='bearer':
                    wheels[-1].append([])
                wheels[-1][-1].append(i)
            yield role,m
    COLORS.update(bearer='ffad42',drop='12978a',peg='ee2611',tea='27623b',jade='85ba40',amber='cd721c',
                  red='bc3221',gold='ffc940',silk='fff6d9',journal='412829')
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'First flush'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        a = t*np.pi/48
        for sign in (1,-1):
            q = np.column_stack([0*t,0*t,sign*np.sin(a),np.cos(a)])
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for b,groups in enumerate(wheels):
            center = np.array([0.,11.,BAYS[b]])
            parent = len(nodes)
            for j,group in enumerate(groups):
                local = np.array(pivot(j-1)) if j else center
                origin = center+local if j else center
                children = [ids[k] for k in group]
                moved.update(children)
                for n in children:
                    mat = nodes[n]['matrix']
                    mat[12:15] = (mat[12:15]-origin).tolist()
                if j:
                    nodes[parent]['children'].append(len(nodes))
                else:
                    roots.append(parent)
                anim['channels'].append(dict(sampler=(b+bool(j))%2,target=dict(node=len(nodes),path='rotation')))
                nodes.append(dict(translation=local.tolist(),children=children))
        roots[:] = [n for n in roots if n not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'uji_meguri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.45,-1],[0,14,0],94,None),
             ('interior',[.48,.32,-1],[4,10,-28],27,None),
             ('section',[0,.02,-1],[0,14,-28],49,None),
             ('joinery',[1,.43,-.55],[8,9.78,-30],1.85,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (z>-31.1)&(x<14)&(y<21)
        if i==2:
            return (z>-31.1)&(z<-23)
        if i==3:
            keep = (x>7)&(x<9)&(abs(z+30)<.95)&np.isin(roles,['bearer','drop','peg'])
            tri[roles=='peg'] += [.88,0,0]
            tri[roles=='drop'] += [0,.77,0]
            return keep
        return y>-1
    compare('uji_meguri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
