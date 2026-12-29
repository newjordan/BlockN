"""python -m scripts.echizen_suki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_suki import members, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    four_bar(path,members,groups,.78,'Cascade dip',41,5)


def four_bar(path,members,groups,radius,label,angle,delay):
    export(path,members)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = label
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
            bay,i = divmod(j,3)
            a = np.deg2rad(angle)*np.sin(t*np.pi/2-bay*np.pi/delay)
            roots.append(len(nodes))
            node = dict(children=children,translation=pivot)
            if i==2:
                field,kind = 'translation','VEC3'
                values = pivot + np.column_stack((radius*(np.cos(a)-1),radius*np.sin(a),0*t))
            else:
                field,kind = 'rotation','VEC4'
                values = np.column_stack((0*t,0*t,np.sin(a/2),np.cos(a/2)))
            node[field] = values[0].tolist()
            nodes.append(node)
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes)-1,path=field)))
            anim['samplers'].append(dict(input=clock,output=accessor(values,kind),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    COLORS.update(fork='b53920',key='ffc34a',bush='0a9396',shaft='452530',wheel='ba3628',
                  collar='ffae28',pin='89282d',capnut='ffa625',pulp='84d6c4',reed='fff7c7',
                  rim='93331a',hanger='eb912e',silk='de4821',kurin='ffc43a',paper='fff1dc')
    path = OUT/'echizen_suki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.49,-1],[0,14,-10],94,None),
             ('interior',[.45,.66,-1],[0,3,-26],8.8,(2,-28)),
             ('section',[-1,.12,-.06],[0,10,-11],56,(0,-.01)),
             ('joinery',[.65,.44,-1],[1.65,5.6,-28.45],3.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<4)&(abs(z+26)<3.5)
        if i==2:
            return np.ones(len(x),bool)
        if i==3:
            keep = (abs(x-1.65)<.8)&(abs(z+28.45)<.6)&np.isin(roles,['fork','key','bush','collar','shaft'])
            for role,shift in [('bush',-.82),('collar',-1.04)]:
                tri[keep&(roles==role),:,2] += shift
            tri[keep&(roles=='key'),:,1] += .75
            return keep
        return y>=-.25
    compare('echizen_suki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
