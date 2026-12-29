"""python -m scripts.nagoya_chahakobi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_chahakobi import members, doll, wheels, SITES, AXLES, RADIUS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Serve and return'
        t = np.linspace(0,10,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        body,gear = len(list(doll())),len(list(wheels()))
        start = len(ids)-(body+2*gear)*len(SITES)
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
            travel = -7*np.sin(t*np.pi/10)**(2+abs(j-7)*.5)
            pos = np.tile(np.array(site,float),(len(t),1))
            pos[:,2] += travel
            children = group(site,body)
            roots.append(len(nodes))
            channel(len(nodes),'translation',pos)
            nodes.append(dict(children=children,translation=list(site)))
            angle = travel/RADIUS
            q = np.column_stack((np.sin(angle/2),0*t,0*t,np.cos(angle/2)))
            for z in AXLES:
                children.append(len(nodes))
                channel(len(nodes),'rotation',q)
                stock = group(np.add(site,[0,0,z]),gear)
                nodes.append(dict(children=stock,translation=[0,0,z]))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='287884',kimono='bb2842',obi='f0ae23',face='ffdeb9',hand='ffdeb9',
                  sleeve='a21a36',lacquer='23172a',lip='c22545',porcelain='faf5e9',matcha='729539',
                  wheel='cc7832',shaft='733520',drive='f6bf56',cotter='ba183c',hanger='177374',
                  tatami='dad397',cushion='394075',tray='371323')
    path = OUT/'nagoya_chahakobi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.5,-1],[20,10,0],109,None),
             ('interior',[.69,.29,-1],[20,4.4,-21],7,(0,20)),
             ('section',[-1,.03,0],[0,12,1],78,(0,.01)),
             ('joinery',[.53,.45,-1],[20,2.38,-21.82],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-20)<3)&(z<-16)
        if i==2:
            return abs(x)<8
        if i==3:
            keep = (abs(x-20)<2)&(z<-21)&np.isin(roles,['wheel','shaft','drive','cotter','hanger'])
            for role,d in [('wheel',.59),('cotter',.99)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None]-20)
            tri[keep&(roles=='hanger'),:,1] += .56
            return keep
        return np.ones(len(x),bool)
    compare('nagoya_chahakobi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
