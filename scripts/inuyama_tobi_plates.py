"""python -m scripts.inuyama_tobi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inuyama_tobi import members, flyer, legs, SITES, HIP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Tuck and roll'
        t = np.linspace(0,10,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        a,b = len(list(flyer('jade'))),len(list(legs()))
        start = len(ids)-len(SITES)*(a+b)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        def group(count,pivot,offset,angle,extra):
            nonlocal start
            children = [ids[i] for i in range(start,start+count)]
            start += count
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            idx = len(nodes)
            nodes.append(dict(children=children+extra,translation=list(offset),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            return idx
        for j,p in enumerate(SITES):
            phase = np.pi*t/5+(j-4)*np.pi/4
            angle = (-1)**j*(2*phase-.73*np.sin(2*phase))
            roots.append(group(a,p,p,angle,[len(nodes)+1]))
            group(b,p+HIP,HIP,1.41*np.sin(phase)**2,[])
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='e92c1a',indigo='172859',jade='008578',silk='fff2d4',gilt='ffc224',
                  face='ffe1bb',ink='151124',blush='f68568',obi='ffa31b',hachimaki='ff3034',
                  bar='ffc049',button='117d86',grip='f5b780',outrigger='b23422',thigh='212949',
                  tabi='ffefd1',street='bfa68b',lantern='ffbc58',kawara='283750')
    path = OUT/'inuyama_tobi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.43,-1],[20,11,-6],131,None),
             ('interior',[.63,.29,-1],[20,13,-36],11,(0,20)),
             ('section',[-1,.03,0],[20,13,-32],30,(0,19.99)),
             ('joinery',[.78,.55,-1],[20,14,-36],10,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<5.9)&(z<-21)&(roles!='street')
        if i in (1,2):
            return center
        if i==3:
            keep = center&np.isin(roles,['bar','outrigger','grip','button'])
            for role,d in [('button',1.6),('outrigger',.72)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None]-20)
            tri[keep&(roles=='bar'),:,1] += 1.3
            return keep
        return np.ones(len(x),bool)
    compare('inuyama_tobi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
