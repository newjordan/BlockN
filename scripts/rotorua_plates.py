"""python -m scripts.rotorua_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rotorua import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake="54899a",reed="c8975e",rush="b77a43",red="b52f1b",cream="ffedc6",ebony="281919",port="c14819",starboard="813521",sleeper="643323",flax="ffbe25",strake="713226")
    path = OUT/'rotorua.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.49,-1],[0,6,0],116,None),
             ('interior',[.39,.46,-1],[0,8,0],34,None),
             ('section',[0,0,-1],[0,10,0],30,None),
             ('joinery',[.58,.61,-1],[0,2,0],6.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<14)&(tri[:,:,2].max(1)>=-10)&(tri[:,:,2].min(1)<24)&~np.isin(roles,['reed','rush','purlin','lake'])
        if i==2:
            return (abs(x)<14)&(((tri[:,:,2].min(1)<1.2)&(tri[:,:,2].max(1)>-1.2))|np.isin(roles,['board','purlin','ebony']))
        if i==3:
            keep = (abs(x)<3)&(abs(z)<1.21)&np.isin(roles,['port','starboard','sleeper','flax'])
            tri[roles=='port'] -= [.56,0,0]
            tri[roles=='starboard'] += [.56,0,0]
            tri[roles=='sleeper'] -= [0,.58,0]
            tri[roles=='flax'] += [0,.62,0]
            return keep
        return np.ones(len(tri),bool)
    compare('rotorua',tri,rgb,views,filters)


if __name__=='__main__':
    main()
