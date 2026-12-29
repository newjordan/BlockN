"""python -m scripts.hirosaki_tsuru_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki_tsuru import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"flame":[1,.34,.04]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Nine bows in snow'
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
            bay,k = divmod(j,5)
            bend = .68+.42*np.cos(t*np.pi/4+(bay-4)*.81)
            # Local differences of absolute inclinations (-1,-.35,.35,1,0).
            angle = bend*(-1,.65,.70,.65,-1)[k]
            if not k:
                roots.append(len(nodes))
                offset = pivot.tolist()
            else:
                nodes[-1]['children'].append(len(nodes))
                offset = (pivot-stock[j-1][0]).tolist()
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ivory='fffce9',snow='cfdfed',ink='171b34',eye='100a1b',bill='ffab13',
                  crown='eb1822',prong='cb4a26',stud='ffb31e',throat='18525a',band='ffe791',
                  axle='673523',flame='ff912a',plank='92382a',kawara='263343')
    path = OUT/'hirosaki_tsuru.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.46,-1],[20,10,4],116,None),
             ('interior',[1,.22,-.32],[20,6,-25],19,(0,20.01)),
             ('section',[-1,.12,0],[0,10,5],90,(0,-.01)),
             ('joinery',[.58,.43,-1],[20,5.96,-26],3.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<4)&(z<-18)&(z>-32)
        if i==3:
            keep = (abs(x-20)<1)&(z<-25)&(z>-26.99)&((roles=="throat")|(y<6.25))&np.isin(roles,['prong','stud','axle','throat'])
            for role,d in [('stud',.93),('prong',.48)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None]-20)
            tri[keep&(roles=='axle'),:,2] -= .79
            return keep
        return np.ones(len(y),bool)
    compare('hirosaki_tsuru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
