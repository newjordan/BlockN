"""python -m scripts.owari_taka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.owari_taka import members, poles, vaulter, SITES, TIP
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Vault relay'
        t = np.linspace(0,10,601)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        a,b = len(list(poles())),len(list(vaulter(0)))
        start = len(ids)-len(SITES)*(a+b)
        moved = {ids[i] for i in range(start,len(ids))}
        roots[:] = [i for i in roots if i not in moved]
        def group(count,pivot,offset,angle,extra):
            nonlocal start
            children = [ids[i] for i in range(start,start+count)]
            start += count
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            q = np.column_stack((np.zeros((len(t),2)),np.sin(angle/2),np.cos(angle/2)))
            idx = len(nodes)
            nodes.append(dict(children=children+extra,translation=list(offset),rotation=q[0].tolist()))
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=idx,path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            return idx
        for j,p in enumerate(SITES):
            phase = np.pi*t/5+(j-3)*2*np.pi/7
            lean = 1.18*np.sin(phase)
            roll = np.pi*(1+np.cos(phase))*.5
            roots.append(group(a,p,p,lean,[len(nodes)+1]))
            group(b,p+TIP,TIP,roll-lean,[])
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scarlet='e92c1a',indigo='172859',jade='008578',silk='fff2d4',gilt='ffc224',
                  face='ffe1bb',ink='151124',blush='f68568',obi='ffa31b',hachimaki='ff3034',
                  bonnet='db6531',palm='bc843d',butterfly='ffce38',bamboo='c33c28',socket='853024',handle='593020',arbor='b25725',upper='00877b',lower='ef4927',button='ffca38',
                  spoke='952316',pivot='e6a152',grip='f5b780',outrigger='b23422',thigh='212949',
                  tabi='ffefd1',street='bfa68b',lantern='ffbc58',kawara='283750')
    path = OUT/'owari_taka.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.36,-1],[20,11,-8],145,None),
             ('interior',[.48,.28,-1],[20,17,-38],17,(2,-41.2)),
             ('section',[-1,.04,0],[20,13,-34],31,(0,19.99)),
             ('joinery',[.56,.51,-1],[20,19.08,-40.89],2.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        center = (abs(x-20)<9)&(z<-22)&(roles!='street')
        if i==1:
            return center&~((z>-37)&np.isin(roles,['indigo','silk','lattice','kawara','taruki']))
        if i in (1,2):
            return center
        if i==3:
            keep = center&((roles=='handle')|((z<-40)&np.isin(roles,['bonnet','palm','butterfly'])))
            tri[keep&(roles=='bonnet'),:,1] -= .54
            tri[keep&(roles=='palm'),:,1] += .54
            tri[keep&(roles=='butterfly'),:,2] -= .55
            tri[keep&(roles=='handle'),:,2] += 1.18
            return keep
        return np.ones(len(x),bool)
    compare('owari_taka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
