"""python -m scripts.osaka_ude_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_ude import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Level palms'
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
            actor,part = divmod(j,6)
            side,i = divmod(part,3)
            phase = t*np.pi/2-actor*np.pi/4+side*np.pi
            upper = 46+18*np.sin(phase)
            lower = 48+19*np.cos(phase)
            h = np.deg2rad((upper,lower,90-upper-lower)[i])*(side-.5)
            q = np.column_stack((0*t,0*t,np.sin(h),np.cos(h)))
            if i:
                nodes[-1]['children'].append(len(nodes))
                offset = (np.array(pivot)-stock[j-1][0]).tolist()
            else:
                roots.append(len(nodes))
                offset = pivot
            nodes.append(dict(children=children,translation=offset,rotation=q[0].tolist()))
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
    COLORS.update(ear='ce5625',tongue='049393',button='ffca44',spindle='542831',
                  jade='008d81',purple='713480',scarlet='ef361c',ivory='fff5d8',ink='221826',
                  silk='bc2233',night='263455',foam='438eac',mat='e0ba6a',lamp='ff612a')
    path = OUT/'osaka_ude.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.43,-1],[0,11,-6],109,None),
             ('interior',[.13,.14,-1],[0,7,0],15,(2,-3)),
             ('section',[-1,.14,-.12],[0,11,-7],49,(0,-.01)),
             ('joinery',[1,.48,-.62],[1,8,0],3.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((abs(x)<6)|(roles=="board"))&(y<14)
        if i==2:
            return abs(x)<5.8
        if i==3:
            keep = (abs(x-1)<.6)&(abs(y-8)<.65)&np.isin(roles,['ear','button','tongue','spindle'])
            for role,shift in [('button',1),('ear',.53)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += np.sign(z[mask,None])*shift
            return keep
        return y>=0
    compare('osaka_ude',tri,rgb,views,filters)


if __name__=='__main__':
    main()
