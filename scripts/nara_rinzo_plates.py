"""python -m scripts.nara_rinzo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara_rinzo import members, rotor, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"light":[1,.65,.21]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Scripture vigil'
        t = np.linspace(0,8,385)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        stock = SITES
        count = len(list(rotor()))
        start = len(ids)-count*len(stock)
        for j,(x,z) in enumerate(stock):
            pivot = np.array([x,0,z])
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            angle = (-1)**j*2*np.pi*(t/8-np.sin(np.pi*t/4)/(2*np.pi))
            roots.append(len(nodes))
            offset = pivot.tolist()
            q = np.column_stack((np.sin(angle[:,None]/2)*np.array([0,1,0]),np.cos(angle/2)))
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(light='ffda66',gold='ffbe43',jade='147375',night='1c2535',court='49465a',
                  shoe='b04526',liner='24baa8',journal='ecab52',axle='ffc983',drawer='b6252a',
                  label='fff1cd',pull='ffba24',eave_roof='40526a',sorin='ffbe35',hashira='c73622')
    path = OUT/'nara_rinzo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.66,-1],[0,12,2],122,None),
             ('interior',[.43,.4,-1],[0,4,-28],15,(2,-28.01)),
             ('section',[-1,.02,0],[0,17,2],104,(0,.01)),
             ('joinery',[.68,.59,-1],[0,1.37,-28],4.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<7)&(abs(z+28)<7)&(y>0)
        if i==2:
            return abs(x)<8
        if i==3:
            keep = (abs(x)<2)&(abs(z+28)<2)&np.isin(roles,['shoe','liner','journal'])
            for role,d in [('liner',.65),('journal',1.53)]:
                tri[keep&(roles==role),:,1] += d
            return keep
        return np.ones(len(x),bool)
    compare('nara_rinzo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
