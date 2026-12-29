"""python -m scripts.takayama_mayu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_mayu import fixed, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(heart="48241c",cheek="db8f40",bank="ecb260",stud="ffb427",shoe="213342",slide="cf3021",rail="694626",eye="ffbc11",thread="fff281",ray="ae2514",street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    t = np.arange(601)/60
    tracks = []
    def local():
        yield from fixed()
        for pos,yaw,a,parts in groups(t):
            stock = list(parts)
            tracks.append((pos,yaw,a,len(stock)))
            yield from stock
    export(path,local,emission={'lantern':[1,.26,.01]})

    def populate(doc,nodes,ids,anim,accessor):
        clock = accessor(t[:,None],'SCALAR')
        first = len(ids)-sum(row[-1] for row in tracks)
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for i in range(first,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for pos,yaw,a,n in tracks:
            node = dict(children=[ids[i] for i in range(first,first+n)],translation=pos[0].tolist())
            first += n
            def drive(key,data,kind='VEC3'):
                node[key] = data[0].tolist()
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
                anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
            if np.any(pos!=pos[0]):
                drive('translation',pos)
            if a is not None:
                c,s = np.cos(yaw/2),np.sin(yaw/2)
                u,v = np.cos(a/2),np.sin(a/2)
                drive('rotation',np.column_stack([s*v,s*u,c*v,c*u]),'VEC4')
            roots.append(len(nodes))
            nodes.append(node)
    rig(path,populate)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'takayama_mayu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],157,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.42,.23,-1],[20,9,-24],21,(2,-24.03)),
             ('joinery',[-.59,.42,-1],[20,12,-24.7],7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-20)<6)&(z>-29)&(z<-18)&~np.isin(roles,['street','silk','lattice'])
        if i==3:
            keep = (y>10)&(abs(x-20)<3)&(abs(z+24)<2.2)&np.isin(roles,['heart','cheek','bank','stud','rail','slide','shoe','stem','eye'])
            for role,d in [('cheek',-.55),('bank',.55),('stud',0)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d if d else .55*np.sign(x[mask,None]-20)
            tri[keep&np.isin(roles,['rail','slide','shoe','eye','stem']),:,2] -= .65
            return keep
        return np.ones(len(x),bool)
    compare('takayama_mayu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
