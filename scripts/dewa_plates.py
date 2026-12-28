"""python -m scripts.dewa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dewa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shoe='a0492e',raker='dd9246',snow='e1eff6',crag='627383',
                  rail='c03c24',step='eac588',landing='c58c54',bark='426078',
                  cedar='577893',gold='fbb645',windwall='975531',tie='aa4023')
    path = OUT/'dewa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.41,-.56],[0,14,56],121,None),
             ('interior',[-.49,.28,-1],[0,7,16],15,None),
             ('section',[0,0,-1],[0,11,38],19,None),
             ('joinery',[-.55,.57,-1],[-5,.12,3.2],3.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>9.001)&(z<26.999)&(tri[:,:,2].min(1)>=8.8)&(tri[:,:,2].max(1)<=27.2)&~np.isin(roles,["bark","cedar","keta","snow","crag","tie"])
        if i==2:
            # Recover end caps only at this bay elevation.
            cap = (abs(z-36)<1e-5)|(abs(z-45)<1e-5)
            caps = cap&(((roles=="keta")&(abs(y-15.475-.32*x)<.13))|((roles=="foundation")&(abs(y-8.3)<.71)))
            mid = (tri[:,:,2].min(1)+tri[:,:,2].max(1))/2
            return caps | (mid>36)&(mid<45)&(tri[:,:,2].min(1)>=35.7)&(tri[:,:,2].max(1)<=45.3)&~((abs(mid-40.5)>4.15)&np.isin(roles,["ishi","pad","kusabi"] ))
        if i==3:
            keep = (abs(z-3.2)<1)&(z>2.3)&np.isin(roles,['shoe','raker','kusabi'])
            tri[keep&(roles=='raker'),:,1] += .97
            tri[keep&(roles=='kusabi'),:,2] -= 1.21
            return keep
        return np.ones(len(tri),bool)
    compare('dewa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
