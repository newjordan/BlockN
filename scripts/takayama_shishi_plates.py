"""python -m scripts.takayama_shishi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_shishi import members, jaw, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Lion call and response'
        t = np.linspace(0,8,385)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        stock = [(np.array(site),len(list(jaw()))) for site in SITES]
        start = len(ids)-sum(n for _,n in stock)
        for j,(pivot,count) in enumerate(stock):
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            angle = -.76*np.cos(3*np.pi*t/8+j*.39)**6
            roots.append(len(nodes))
            offset = pivot.tolist()
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='e92c1a',indigo='172859',jade='008578',silk='fff2d4',gilt='ffc224',
                  prong='be6028',mandible='ac2317',collar='046a6d',axlepin='f9bd33',
                  ink='191523',skull='ce2817',snout='e94222',mane='172635',brow='ffcd55',
                  ivory='ffecab',tongue='ff6551',beard='ffd862',lip='ef4622',yard='b39c83',kawara='263343')
    path = OUT/'takayama_shishi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.18,.34,-1],[0,12,2],137,None),
             ('interior',[.72,.37,-1],[0,15,-7],10,(0,.02)),
             ('section',[-1,.04,0],[0,13,0],30,(0,-.01)),
             ('joinery',[.9,.64,-1],[0,14,-7],10.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5.9)&(roles!="mane")
        if i==2:
            return abs(x)<5.9
        if i==3:
            keep = (abs(x)<4)&np.isin(roles,['mandible','axlepin','prong','collar'])
            for role,d in [('collar',2),('prong',1)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None])
            tri[keep&(roles=='axlepin'),:,1] += 1.45
            return keep
        return np.ones(len(x),bool)
    compare('takayama_shishi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
