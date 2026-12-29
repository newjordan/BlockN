"""python -m scripts.naruto_shio_plates [--reload]"""
import sys
import numpy as np
from core.architecture.naruto_shio import members, ARMS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    fixed, ships = [], []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role in ('guide','rotor','drum'):
                fixed.append(i)
            else:
                if role=='shoe':
                    ships.append([])
                if ships:
                    ships[-1].append(i)
            yield role,m
    COLORS.update(rotor='bd4724',drum='ffcc44',guide='704226',shoe='1da59e',keel='f89a35',key='cc2417',
                  gold='ffc841',red='ef3421',blue='0b428c',silk='fff3cd',sea='125581',foam='77eee7',seat='832522')
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Ebb and flood'
        t = np.linspace(0,48,1153)
        clock = accessor(t[:,None],'SCALAR')
        def channel(key,data,kind):
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=key)))
            anim['samplers'].append(dict(input=clock,output=accessor(data,kind),interpolation='LINEAR'))
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for group in [fixed,*ships] for i in group}
        roots[:] = [n for n in roots if n not in moved]
        rotor = [ids[i] for i in fixed]
        a = t*np.pi/48
        for i in ARMS:
            b = i*np.pi/3
            delta = -12*np.sin(a)**2
            channel('translation',np.column_stack([delta*np.cos(b),0*t,-delta*np.sin(b)]),'VEC3')
            rotor.append(len(nodes))
            nodes.append(dict(children=[ids[j] for j in ships[i]]))
        channel('rotation',np.column_stack([0*t,np.sin(a),0*t,np.cos(a)]),'VEC4')
        roots.append(len(nodes))
        nodes.append(dict(children=rotor))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'naruto_shio.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,1.6,-1],[0,11,0],112,None),
             ('interior',[-1,.4,-.5],[31,10,0],32,(2,-2)),
             ('section',[0,.035,-1],[0,10,0],108,(2,0)),
             ('joinery',[.58,.57,-1],[26,1.75,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>20)&(abs(z)<15)
        if i==2:
            return abs(z)<9
        if i==3:
            keep = (x>15)&(abs(z)<2)&np.isin(roles,['shoe','guide','keel','key'])
            tri[roles=='keel'] += [0,1,0]
            tri[roles=='key'] += [0,1,-1.65]
            return keep
        return y>-2
    compare('naruto_shio',tri,rgb,views,filters)


if __name__=='__main__':
    main()
