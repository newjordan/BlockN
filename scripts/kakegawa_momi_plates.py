"""python -m scripts.kakegawa_momi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kakegawa_momi import members, stations
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shoe' and (not groups or len(groups[-1])==240):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Momi'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(group,p) in enumerate(zip(groups,stations(),strict=True)):
            children = [ids[n] for n in group]
            moved.update(children)
            theta = time*np.pi + i*np.pi/8
            for axis,offset,parts in [(0,.32*np.cos(theta),children[8:]),
                                      (2,.32*np.sin(theta),children[:8])]:
                if axis==2:
                    parts.append(len(nodes)-1)
                    roots.append(len(nodes))
                delta = np.zeros((len(time),3))
                delta[:,axis] = offset
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='translation')))
                anim['samplers'].append(dict(input=clock,output=accessor(delta,'VEC3'),interpolation='LINEAR'))
                nodes.append(dict(children=parts))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='94735a',tea='62923c',bud='a1cd50',hedge='486931',flush='7d9a36',
                  way='15817e',gib='ffc334',sleeper='994123',shoe='e48142',bed='ffcd89',
                  hashira='ae391e',gold='edb140',platen='ce7832',rim='b32c15',taruki='a45229')
    path = OUT/"kakegawa_momi.glb"
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.83,-1],[0,10,0],126,None),
             ('interior',[.55,.72,-1],[6,8,-4],16,None),
             ('section',[1,0,0],[0,14,0],90,(0,3)),
             ('joinery',[.74,.66,-1],[3.78,7,-4],4.9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-6)<9)&((abs(z+4)<4)|(roles=='board'))&(y<11)&(y>5.7)
        if i==3:
            keep = (abs(x-3.78)<.4)&(abs(z+4)<2)&(y<6.95)&np.isin(roles,['way','shoe','gib','sleeper'])
            tri[roles=='gib'] += [.62,.6,-.35]
            tri[roles=='way'] += [0,.48,0]
            tri[roles=='shoe'] += [0,1.1,0]
            return keep
        return y>-3
    compare('kakegawa_momi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
