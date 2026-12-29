"""python -m scripts.aizu_hasu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aizu_hasu import members, petal, hinges
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"moon":[1,.65,.21]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Moat moonrise'
        t = np.linspace(0,8,385)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        stock = list(hinges())
        count = len(list(petal()))
        start = len(ids)-count*len(stock)
        for j,(pivot,frame) in enumerate(stock):
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            angle = 1.32*np.sin(np.pi*t/8+j//6*.49)**2
            roots.append(len(nodes))
            offset = pivot.tolist()
            q = np.column_stack((np.sin(angle[:,None]/2)*frame[:,0],np.cos(angle/2)))
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(moon='ffda66',silk='fff2cd',blush='ff87ad',rib='cd3154',moat='237e92',
                  spindle='ffb922',heel='d54539',stile='b96c34',washer='118478',dais='632437')
    path = OUT/'aizu_hasu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.56,-1],[20,10,1],105,None),
             ('interior',[.43,.53,-1],[20,4,-25],11,(2,-25)),
             ('section',[-1,.03,0],[0,12,2],67,(0,.01)),
             ('joinery',[.65,.42,1],[20,2.85,-23.5],3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<6)&(z<-18)
        if i==2:
            return abs(x)<9
        if i==3:
            keep = (abs(x-20)<.7)&(abs(z+23.5)<.85)&np.isin(roles,['heel','spindle','stile','washer'])
            for role,d in [('washer',.54),('stile',.25)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None]-20)
            tri[keep&(roles=='spindle'),:,1] += .83
            return keep
        return np.ones(len(x),bool)
    compare('aizu_hasu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
