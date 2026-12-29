"""python -m scripts.himeji_taiko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.himeji_taiko import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Muster roll'
        t = np.linspace(0,4,193)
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
            phase = (t*48-4*(j//3))%48
            node = dict(children=children,translation=pivot)
            if j%3:
                key = 'rotation'
                h = -.24*(1+(-1)**j*np.cos(phase*np.pi/24))
                q = np.column_stack((np.sin(h),0*t,0*t,np.cos(h)))
            else:
                key = 'translation'
                recoil = .08*np.sin(np.pi*np.minimum(phase%24,12)/12)**2
                q = np.column_stack((0*t,0*t,recoil))+pivot
            node[key] = q[0].tolist()
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4' if j%3 else 'VEC3'),interpolation='LINEAR'))
            nodes.append(node)
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='b09e82',aka='be2115',beni='982217',hide='ffe3ac',stud='502815',
                  hoop='273142',boss='bb2917',drift='ffc033',tenon='df7334',cheek='177877',
                  collar='fd9812',axle='f1bc55',hammer='f7b743',wrap='ba3521',batten='d44b1f')
    path = OUT/'himeji_taiko.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.45,.54,-1],[0,12,19],105,None),
             ('interior',[.48,.38,-1],[0,6,0],17,(2,-5)),
             ('section',[-1,.06,-.14],[0,10,0],27,(0,0)),
             ('joinery',[.7,.55,-1],[1.2,2.7,-1.84],2.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<12)&(abs(z)<6)&~np.isin(roles,["kawara","fascia","taruki","ridge"])
        if i==2:
            return (abs(x)<6)&(abs(z)<8)
        if i==3:
            keep = np.isin(roles,['axle','boss','cheek','sleeper','tenon','collar','drift','bachi'])&(x>0)&(x<2)&(abs(z+1.84)<.7)
            tri[keep&(roles=='drift'),:,2] -= .55
            tri[keep&(roles=='sleeper'),:,1] -= .28
            tri[keep&(roles=='collar')&(x>1),:,0] += .27
            return keep
        return y>-2
    compare('himeji_taiko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
