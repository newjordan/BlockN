"""python -m scripts.kiso_kujaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_kujaku import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Peacock river'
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
            # Starting pose fully spread for static viewers; close in a wave.
            u = np.clip((np.minimum(t,8-t)-.18*(j//15))/2,0,1)
            h = np.deg2rad((j%15-7)*(5+4.8*np.cos(np.pi*u)))/2
            q = np.column_stack((0*t,0*t,np.sin(h),np.cos(h)))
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
    COLORS.update(blade='c83a22',ebony='332042',silk='008b88',iris='1c598b',eye='251837',
                  glint='fffedc',head='dd4625',pin='f4ba52',seat='098582',lip='e89232',
                  liner='fce5a9',deck='c48251',haunch='ad5022',pile='572c2b')
    path = OUT/'kiso_kujaku.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.29,-1],[0,13,0],115,None),
             ('interior',[-1,.33,-.48],[0,13,0],23,(0,-8)),
             ('section',[-1,.08,-.21],[0,15,0],44,(0,-.1)),
             ('joinery',[1,.42,-.55],[0,1.2,-9],5.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<15)&(tri[:,:,1].max(1)<18.64)
        if i==2:
            return abs(x)<7
        if i==3:
            keep = (abs(x)<6)&(z<-7.91)&((z<-9.9)|(z>-8.25)|(roles=="pin"))
            for role,shift in [("head",-1.35),("blade",-.65),("lip",.23),("liner",.52),("seat",1.14)]:
                tri[keep&(roles==role),:,2] += shift
            return keep&np.isin(roles,["head","blade","lip","liner","seat","pin"])
        return y>-4
    compare('kiso_kujaku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
