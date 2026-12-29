"""python -m scripts.edo_dezome_plates [--reload]"""
import sys
import numpy as np
from core.architecture.edo_dezome import members, drum, PIVOTS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(snow="fff9df",street="897674",spline="ffaf15",lacquer="a72310",pole="814632",stop="2b5361",scarlet='db2c18',rose='fd7496',ivory='fff8dc',gold='ffb721',indigo='202458',
                  court='413b55',glow='ffdf72',ink='391932',tassel='ea3521',band='114e5a',
                  spindle='b13a22',east='ffbd55',west='bd7133',bud='ffcc18',lip='672e23')
    export(path,members,emission={'glow':[1,.54,.09]})
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,12,721)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        counts = [len(list(drum(k))) for k in (0,1)]
        start = len(ids)-len(PIVOTS)//2*sum(counts)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        for j,p in enumerate(PIVOTS):
            n = counts[j%2]
            kids = [ids[i] for i in range(start,start+n)]
            start += n
            for i in kids:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-p).tolist()
            phase = np.pi*t/6
            angle = (-1)**j*((2+j%2)*phase+.54*np.sin(phase+j//2))
            q = np.zeros((len(t),4))
            q[:,1],q[:,3] = np.sin(angle/2),np.cos(angle/2)
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            nodes.append(dict(children=kids,translation=list(p),rotation=q[0].tolist()))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'edo_dezome.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.12,.31,-1],[20,12,-12],160,None),
             ('interior',[.5,.92,-1],[32,9,0],27,(2,-3.6)),
             ('section',[-1,.04,0],[20,14,-15],85,(0,20)),
             ('joinery',[.61,.57,-1],[20,17,-40],4.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-20)&(y<14.18)&~np.isin(roles,["plaster","kawara","taruki","renji","fascia","sill","cap","gable","barge"])
        if i==3:
            keep = (abs(x-20)<1)&(abs(z+40)<1)&(abs(y-17)<1)&np.isin(roles,['west','east','spline','stop','pole'])
            for name,d in [('west',-.91),('east',.91)]:
                tri[keep&(roles==name),:,0] += d
            tri[keep&(roles=='spline'),:,1] += 1
            tri[keep&(roles=='stop'),:,1] -= .54
            return keep
        return np.ones(len(x),bool)
    compare('edo_dezome',tri,rgb,views,filters)


if __name__=='__main__':
    main()
