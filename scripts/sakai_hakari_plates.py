"""python -m scripts.sakai_hakari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sakai_hakari import members, BAYS, TREE
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('knife','branch','pan'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Incense assay'
        t = np.linspace(0,10,241)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==7*len(BAYS)
        for j,group in enumerate(groups):
            i,k = divmod(j,7)
            parent,x,y = TREE[k]
            if not k:
                base = len(nodes)
                pivots,angles = [],[]
            local = np.array([x,y,0] if k else BAYS[i])
            p = local+pivots[parent] if k else local
            pivots.append(p)
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            phase = np.pi*t/5
            absolute = np.deg2rad((10 if not k else 13*(-1)**k if k<3 else 0)*
                                  np.sin(phase*(1 if not k else 2))*(-1)**i)
            angles.append(absolute)
            a = (absolute-angles[parent] if k else absolute)/2
            zero = np.zeros_like(a)
            out = accessor(np.column_stack([zero,zero,np.sin(a),np.cos(a)]),'VEC4')
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            (nodes[base+parent]['children'] if k else roots).append(len(nodes))
            nodes.append(dict(children=children,translation=local.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='246781',paper='ffdd98',seal='ce2918',vermilion='d84220',mast='aa532a',
                  bed='258988',knife='f6b728',lever='c97130',pin='21bca5',shoe='a63117',
                  branch='e89332',silk='fff5bb',pan='ecab2b',lip='ffda6a',weight='267a80')
    path = OUT/'sakai_hakari.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.45,.42,-1],[0,11,0],101,None),
             ('interior',[-.94,.38,-1],[7,4,-4],18,(2,-10)),
             ('section',[.02,.09,-1],[7,3.6,-5],12,(2,-5)),
             ('joinery',[.56,.52,-1],[7,.65+6,-5],3.5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-7)<20)&(y<10)&(y>=-.2)&(abs(z)<12.5)
        if i==2:
            return (abs(x-7)<6)&(abs(z+5)<1.2)&(y<8)
        if i==3:
            keep = (abs(x-7)<2)&(abs(z+5)<.5)&np.isin(roles,['knife','pin','bed','lever','shoe'])
            for r,d in [('bed',-.31),('shoe',.27),('lever',.83),('pin',.83)]:
                tri[keep&(roles==r),:,1] += d
            tri[keep&(roles=='pin'),:,2] -= .95
            return keep
        return y>-5
    compare('sakai_hakari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
