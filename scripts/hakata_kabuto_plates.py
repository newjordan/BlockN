"""python -m scripts.hakata_kabuto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakata_kabuto import members, load, crew, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Seven teams sprint'
        t = np.linspace(0,10,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        body,gear = len(list(load('ruby'))),len(list(crew(True)))
        start = len(ids)-(body+gear)*len(SITES)
        def group(pivot,count):
            nonlocal start
            children = [ids[i] for i in range(start,start+count)]
            start += count
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            return children
        def channel(node,key,data):
            i = len(anim['samplers'])
            anim['channels'].append(dict(sampler=i,target=dict(node=node,path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,'VEC'+str(data.shape[1])),interpolation='LINEAR'))
        for j,site in enumerate(SITES):
            phase = (1-np.cos(t*np.pi/10))/2
            travel = -(18+j%4)*phase
            lift = .09*np.sin(phase*np.pi*(20+j))**2
            root = len(nodes)
            roots.append(root)
            channel(root,'translation',np.column_stack((0*t+site[0],0*t,site[2]+travel)))
            nodes.append(dict(children=[root+1,root+2],translation=list(site)))
            channel(root+1,'translation',np.column_stack((0*t,lift,0*t)))
            nodes.append(dict(children=group(site,body)))
            channel(root+2,'scale',np.column_stack((0*t+1,1+lift/.83,0*t+1)))
            nodes.append(dict(children=group(site,gear)))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='c5b997',stand='a46539',sash='faf6eb',tabi='29233c',skin='feb88e',
                  happi='234383',pole='d88e43',yoke='88371d',lower='168778',upper='f43c25',
                  lacquer='261925',gilt='ffb421',ruby='b81136',jade='14756a',violet='56267b',sun='ed2812')
    path = OUT/'hakata_kabuto.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.46,-1],[0,7,0],86,None),
             ('interior',[.59,.27,-1],[0,2.55,0],8,(0,.1)),
             ('section',[-1,.04,0],[0,11,7],43,(0,.01)),
             ('joinery',[.68,.57,-1],[0,2.13,0],7.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<3)&(abs(z)<4)&(tri[:,:,1].max(1)<5.01)
        if i==2:
            return abs(x)<3
        if i==3:
            keep = (abs(x)<3)&np.isin(roles,['pole','yoke','lower','upper'])
            for role,d in [('lower',-.38),('upper',.38)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d
                tri[mask,:,1] += 1.06
            tri[keep&(roles=='yoke'),:,1] += .65
            return keep
        return np.ones(len(x),bool)
    compare('hakata_kabuto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
