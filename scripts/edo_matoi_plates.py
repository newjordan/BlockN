"""python -m scripts.edo_matoi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.edo_matoi import members, groups, RAYS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Brigade roll call'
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
            bay,part = divmod(j,1+3*RAYS)
            phase = t*np.pi/2-bay*np.pi/4
            if not part:
                root = len(nodes)
                roots.append(root)
                offset = pivot.tolist()
                half = .86*np.sin(phase/2)
                axis = [0,1,0]
            else:
                ray,k = divmod(part-1,3)
                a = ray*2*np.pi/RAYS
                axis = [-np.sin(a),0,np.cos(a)]
                half = (.24+.11*np.sin(phase+a)) if not k else .036*np.cos(phase+a-k*.8)
                parent = len(nodes)-1 if k else root
                nodes[parent]['children'].append(len(nodes))
                offset = (pivot-stock[j-1 if k else j-part][0]).tolist()
            q = np.column_stack((np.outer(np.sin(half),axis),np.cos(half)))
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='ed2a19',indigo='182b62',teal='008e85',silk='fff9ea',gold='ffc436',
                  neck='ab4723',thrust='127775',key='ffb41f',journal='582522',rotor='dc4522',
                  binding='ffa729',earth='ad9380',bench='784735',kawara='263343',hoop='eb8322')
    path = OUT/'edo_matoi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.46,-1],[20,10,-3],122,None),
             ('interior',[.5,.81,-1],[20,13,-31],11,(2,-31)),
             ('section',[-1,.11,0],[0,12,-1],101,(0,-.01)),
             ('joinery',[.64,.67,-1],[20,16,-31],5.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<5)&(abs(z+31)<5)
        if i==3:
            keep = (abs(x-20)<2)&(abs(z+31)<2)&np.isin(roles,['neck','thrust','key','journal','rotor'])
            tri[keep&(roles=='thrust'),:,1] += 1.14
            mask = keep&(roles=='key')
            tri[mask,:,0] += 1.16*np.sign(z[mask,None]+31)
            tri[keep&(roles=='rotor'),:,1] -= .47
            return keep
        return np.ones(len(x),bool)
    compare('edo_matoi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
