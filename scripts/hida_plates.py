"""python -m scripts.hida_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jaw='bc5921',tie='e9b05c',pin='ffd230',red='bf3119',mast='a66131',
                  iron='536574',brace='cf873b',web='cb8644',coil='efac44',table='ec9541',
                  deck='ae653c',drum='9d2218',column='773b20',rope='efe9aa')
    path = OUT/'hida.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.46,-1],[0,28,6],117,None),
             ('interior',[-.8,.74,-1],[41,23,-12],17,None),
             ('section',[0,0,-1],[0,24,14],80,None),
             ('joinery',[1,.7,-.62],[.5,15,-15],1.64,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].min(1)>30)&(z<-6)&(y<28)&~np.isin(roles,['upright','knee'])
        if i==2:
            return (z>10)&(z<18)&~np.isin(roles,['column','upright','tiebeam','sill','girder','king','rafter','kawara','ridge','deck','knee','table','stand','axle','drum','coil'])&(abs(x)<36.5)
        if i==3:
            keep = np.isin(roles,['jaw','pin','tie'])&(abs(x-.5)<.3)&(abs(z+15)<.6)
            tri[keep&(roles=='pin'),:,1] += .38
            tri[keep&(roles=='tie'),:,2] -= .31
            tri[keep&(roles=='jaw')&(z>-15),:,2] += .26
            tri[keep&(roles=='jaw')&(z<-15),:,2] -= .14
            return keep
        return np.ones(len(tri),bool)
    compare('hida',tri,rgb,views,filters)


if __name__=='__main__':
    main()
