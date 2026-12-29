"""python -m scripts.gion_hashigo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gion_hashigo import members, groups, N
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Ascending procession'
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
            bay,k = divmod(j,N+1)
            # Each tread counter-rotates relative to its parent stringer.
            angle = -np.pi/6 + 1.65*np.sin(t*np.pi/8)**(2+abs(4-bay))
            if not k:
                root = len(nodes)
                roots.append(root)
                offset = pivot.tolist()
            else:
                nodes[root]['children'].append(len(nodes))
                offset = (pivot-stock[j-k][0]).tolist()
                angle = -angle
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='e92c1a',indigo='172859',jade='008578',silk='fff2d4',gilt='ffc224',
                  cheek='b45225',root='008677',pivot='f4b225',button='603327',link='a52817',
                  step='e89b55',nose='ffdb52',yard='b39c83',pin='6c3923',kawara='263343')
    path = OUT/'gion_hashigo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.26,.43,-1],[0,10,1],119,None),
             ('interior',[.8,.5,-1],[0,6,-5],15,(0,.02)),
             ('section',[-1,.09,0],[0,11,1],46,(0,-.01)),
             ('joinery',[.78,.69,-1],[.76,4.2,-7.2],5.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return abs(x)<5.9
        if i==3:
            keep = (x>-2)&(x<3)&((x>0)|(roles=='pivot'))&(z<-4)&np.isin(roles,['pivot','root','cheek','button','strap'])
            tri[keep&(roles=='strap'),:,1] += .7
            for role,d in [('button',.94),('cheek',.48)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None]-1.35)
            return keep
        return np.ones(len(x),bool)
    compare('gion_hashigo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
