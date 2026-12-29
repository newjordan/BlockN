"""python -m scripts.inuyama_kuruma_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inuyama_kuruma import members, carrier, doll, SITES, OFFSETS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Orbital trapeze'
        t = np.linspace(0,10,601)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        a,b = len(list(carrier())),len(list(doll(0)))
        start = len(ids)-len(SITES)*(a+6*b)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        def group(count,pivot,offset,angle,extra):
            nonlocal start
            children = [ids[i] for i in range(start,start+count)]
            start += count
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            q = np.column_stack((np.zeros((len(t),2)),np.sin(angle/2),np.cos(angle/2)))
            idx = len(nodes)
            nodes.append(dict(children=children+extra,translation=list(offset),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            return idx
        for j,p in enumerate(SITES):
            theta = (-1)**j*np.pi*t/5
            roots.append(group(a,p,p,theta,list(range(len(nodes)+1,len(nodes)+7))))
            for k,d in enumerate(OFFSETS):
                phase = (k+j)*np.pi/3
                roll = (-1)**k*(2*theta-.8*(np.sin(2*theta+phase)-np.sin(phase)))
                group(b,p+d,d,roll-theta,[])
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='e92c1a',indigo='172859',jade='008578',silk='fff2d4',gilt='ffc224',
                  face='ffe1bb',ink='151124',blush='f68568',obi='ffa31b',hachimaki='ff3034',
                  key='ffb720',arbor='b25725',upper='00877b',lower='ef4927',button='ffca38',
                  spoke='952316',pivot='e6a152',grip='f5b780',outrigger='b23422',thigh='212949',
                  tabi='ffefd1',street='bfa68b',lantern='ffbc58',kawara='283750')
    path = OUT/'inuyama_kuruma.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.43,-1],[20,11,-6],131,None),
             ('interior',[.5,.25,-1],[20,14,-34],16,(2,-37.6)),
             ('section',[-1,.03,0],[20,13,-31],30,(0,19.99)),
             ('joinery',[.61,.5,-1],[20,18.18,-37],3.85,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<6.4)&(z<-21)&(roles!='street')
        if i in (1,2):
            return center
        if i==3:
            keep = center&(y>17)&(z<-35)&np.isin(roles,['key','arbor','upper','lower','pivot','button','spoke'])
            for role,d in [('button',.55),('spoke',.32)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+37)
            for role,d in [('upper',.74),('lower',-.47),('key',.31)]:
                tri[keep&(roles==role),:,1] += d
            return keep
        return np.ones(len(x),bool)
    compare('inuyama_kuruma',tri,rgb,views,filters)


if __name__=='__main__':
    main()
