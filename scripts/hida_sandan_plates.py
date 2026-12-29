"""python -m scripts.hida_sandan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_sandan import members, jaw, rocker, CHIN, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Three banks: bow and snap'
        t = np.linspace(0,8,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        n,b = len(list(rocker())),len(list(jaw()))
        start = len(ids)-len(SITES)*(n+b)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]

        def group(children,pivot,angle):
            q = np.column_stack((np.sin(angle/2),np.zeros((len(t),2)),np.cos(angle/2)))
            idx = len(nodes)
            nodes.append(dict(children=children,translation=list(pivot),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            return idx

        for j,p in enumerate(SITES):
            phase = np.pi*(t-j/5)/4
            head,chin = [],[]
            for k in range(n+b):
                idx = ids[start+k]
                mat = nodes[idx]['matrix']
                pivot = p if k<n else np.add(p,CHIN)
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
                (head if k<n else chin).append(idx)
            start += n+b
            head.append(group(chin,CHIN,-.72*np.sin(2*phase)**4))
            roots.append(group(head,p,-.24*np.sin(phase)**2))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='e92c1a',indigo='172859',jade='008578',silk='fff2d4',gilt='ffc224',
                  prong='be6028',mandible='ac2317',collar='046a6d',axlepin='f9bd33',
                  ink='191523',skull='ce2817',snout='e94222',mane='172635',brow='ffcd55',
                  ivory='ffecab',tongue='ff6551',beard='ffd862',lip='ef4622',yard='b39c83',kawara='263343')
    COLORS.update(bed='ac4b25',lid='ffbf43',strap='135888',hook='219d87',foot='733a23',barrel='ba6223')
    path = OUT/'hida_sandan.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.34,-1],[0,17,10],103,None),
             ('interior',[.78,.4,-1],[0,10,-2],14,(0,.01)),
             ('section',[-1,.04,0],[0,19,16],65,(0,-.01)),
             ('joinery',[.95,.56,-1],[2.4,10,0],4.1,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5.5)&(z<6)&(roles!='mane')
        if i==2:
            return abs(x)<5.5
        if i==3:
            keep = (abs(x-2.4)<.6)&(abs(z)<1)&np.isin(roles,['bed','lid','strap','hook','foot'])
            tri[keep&(roles=='lid'),:,1] += .54
            side = keep&np.isin(roles,['hook','strap'])
            tri[side,:,2] += .63*np.sign(z[side,None])
            tri[keep&(roles=='hook'),:,1] += .56
            return keep
        return np.ones(len(x),bool)
    compare('hida_sandan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
