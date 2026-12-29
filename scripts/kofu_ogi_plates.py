"""python -m scripts.kofu_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kofu_ogi import BAYS, LEAVES, STEP, members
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
    export(path,stream,emission={'amber':[1,.41,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sunrise in the vineyard'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(BAYS)*len(LEAVES)
        for i,x in enumerate(BAYS):
            fold = .5-.5*np.cos(np.clip((t-i*3)/12,0,1)*2*np.pi)
            for j in LEAVES:
                if not j:
                    continue
                children = [ids[n] for n in groups[i*17+j+8]]
                moved.update(children)
                nodes.append(dict(children=children,translation=[-x,-4,0]))
                roots.append(len(nodes))
                a = -j*STEP*fold/2
                out = accessor(np.column_stack([0*t,0*t,np.sin(a),np.cos(a)]),'VEC4')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
                nodes.append(dict(children=[len(nodes)-1],translation=[x,4,0]))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket='b74d22',rib='ffba68',pin='009188',eye='673722',amber='ffbc38',
                  sun='cf301a',cream='fff0bc',ochre='f3a12c',bearing='964324',shaft='593422',
                  mat='ecd894',seat='346071',gold='ffb930',red='c7301e',ink='192336')
    path = OUT/'kofu_ogi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.49,-1],[0,6,-13],124,None),
             ('interior',[.24,.13,-1],[0,9,0],23,None),
             ('section',[1,.15,-.07],[0,8,-13],56,None),
             ('joinery',[.82,.58,-1],[0,4.6,0],3.05,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z>-9.5)&(y<19)
        if i==2:
            return (x<=.1)&(x>-5)
        if i==3:
            keep = (abs(z)<.1)&(abs(x)<1)&np.isin(roles,['socket','rib','pin','eye'])
            tri[roles=='pin'] += [.91,0,-.17]
            tri[roles=='rib'] += [-.62,.62,0]
            return keep
        return y>-3.1
    compare('kofu_ogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
