"""python -m scripts.kumano_fire_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumano_fire import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pitch='b93a19',resin='ffb229',cup='492b24',shaft='993623',slip='ffb529',
                  hoop='ffcc76',socket='65372b',pile='873621',picket='ba3121',rail='462220',
                  hashira='bf3625',earth='506653',bark='374457',cedar='536077',gold='ffce55')
    path = OUT/'kumano_fire.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.46,-1],[0,15,38],125,None),
             ('interior',[.38,.32,-1],[0,32,63],24,None),
             ('section',[1,0,0],[5,17,36],83,None),
             ('joinery',[.62,.56,-1],[6,1.9,2],5.4,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        tri[:] = stock
        if i in (1,2):
            axis,a,b = (2,60.3,70) if i==1 else (0,3.55,6.9)
            keep = (tri[:,:,axis].max(1)>a)&(tri[:,:,axis].min(1)<b)
            tri[:,:,axis] = np.clip(tri[:,:,axis],a,b)
            return keep & ((abs(x)<17) if i==1 else True)
        if i==3:
            keep = (abs(x-6)<1)&(abs(z-2)<1)&np.isin(roles,['shaft','socket','slip'])
            slips = keep & (roles=='slip')
            for axis,c in [(0,6),(2,2)]:
                faces = tri[slips,:,axis].reshape(4,12,3)
                d = np.sign(np.round(faces.mean((1,2))-c,3))
                tri[slips,:,axis] += .85*d.repeat(12)[:,None]
            tri[slips,:,1] += 1.65
            return keep
        return np.ones(len(tri),bool)
    compare('kumano_fire',tri,rgb,views,filters)


if __name__=='__main__':
    main()
