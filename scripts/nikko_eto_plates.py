"""python -m scripts.nikko_eto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nikko_eto import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Earthly branches'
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
            # Half-turn, pause at flower face, return in mirrored waves.
            u = np.clip((np.minimum(t,8-t)-.22*(j%6))/2,0,1)
            h = (-1)**j*np.pi/4*(1-np.cos(np.pi*u))
            q = np.column_stack((0*t,np.sin(h),0*t,np.cos(h)))
            nodes.append(dict(children=children,translation=pivot,rotation=q[0].tolist()))
            roots.append(len(nodes)-1)
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    COLORS.update(field='173852',glyph='ffd148',stile='bd331b',band='e69926',
                  jaw='da562c',cheekwood='16a293',shaft='f3bd78',thrust='522737')
    path = OUT/'nikko_eto.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.55,-1],[0,6,10],116,None),
             ('interior',[-.43,.26,-1],[0,4,-4],19,(2,-6)),
             ('section',[-1,.09,-.08],[-5,12,0],32,(0,-5)),
             ('joinery',[.52,.82,-1],[-5,.34,-5],1.95,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(abs(z)<9)&(tri[:,:,1].max(1)<9.63)
        if i==2:
            return (abs(x)<10)&(abs(z)<13)&(y>0)
        if i==3:
            keep = np.isin(roles,['jaw','cheekwood','band','shaft','thrust'])&(abs(x+5)<1)&(abs(z+5)<1)&(y<1)
            tri[keep&(roles=='jaw'),:,2] += .42
            tri[keep&(roles=='cheekwood'),:,2] -= .5
            tri[keep&(roles=='band'),:,1] += .51
            return keep
        return y>-6
    compare('nikko_eto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
