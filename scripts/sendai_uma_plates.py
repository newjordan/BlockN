"""python -m scripts.sendai_uma_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_uma import members, groups, THROW, HIPS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sendai gallop'
        t = np.linspace(0,8,385)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        stock = [(pivot,len(list(parts))) for pivot,parts in groups()]
        start = len(ids)-sum(n for _,n in stock)
        for j,(pivot,count) in enumerate(stock):
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            bay,i = divmod(j,7)
            phase = t*np.pi-bay*np.pi/3
            if i<3:
                roots.append(len(nodes))
            else:
                nodes[body]['children'].append(len(nodes))
                pivot = HIPS[i-3]
            node = dict(children=children,translation=pivot)
            if i==2:
                body = len(nodes)
                field,kind = 'translation','VEC3'
                values = pivot+THROW*np.column_stack((np.cos(phase)-1,np.sin(phase),0*t))
            else:
                h = phase/2 if i<2 else .29*np.sin(phase+(i-3)*np.pi/2)
                field,kind = 'rotation','VEC4'
                values = np.column_stack((0*t,0*t,np.sin(h),np.cos(h)))
            node[field] = values[0].tolist()
            nodes.append(node)
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path=field)))
            anim['samplers'].append(dict(input=clock,output=accessor(values,kind),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc237',cloth='dc1928',ivory='fff4d8',mane='171326',bay='663239',
                  chestnut='cb642e',sand='c9ac81',bench='915336',fork='ad4427',drift='ffb920',
                  capstock='168886',shaft='36213a',rim='d69a27',wheel='ab2131',boss='ffcb54',
                  kawara='212940',renji='191626',plaster='fff6dc')
    path = OUT/'sendai_uma.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.37,.51,-1],[20,9,5],113,None),
             ('interior',[.3,.22,1],[20,3,-22],8.4,None),
             ('section',[-1,.18,-.07],[0,10,5],85,(0,-.01)),
             ('joinery',[.68,.58,-1],[21.15,3,-21],3.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<4)&(abs(z+22)<3)&(z<-21.39)
        if i==3:
            keep = (abs(x-21.15)<.8)&np.isin(roles,['fork','capstock','drift','shaft'])
            tri[keep&(roles=='capstock'),:,1] += 1.12
            tri[keep&(roles=='drift'),:,0] += 1.36
            tri[keep&(roles=='shaft'),:,2] -= .55
            return keep
        return np.ones(len(y),bool)
    compare('sendai_uma',tri,rgb,views,filters)


if __name__=='__main__':
    main()
