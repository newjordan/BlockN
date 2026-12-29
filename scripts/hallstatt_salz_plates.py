"""python -m scripts.hallstatt_salz_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hallstatt_salz import members, grade
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shake='b95b32',slate='374c60',copper='50b9a7',rack='bd7840',dog='eb3519',
                  yoke='e6b668',salt='fffdeb',bin='ba401e',rail='643728',runner='eea231',
                  web='cd8244',pier='985025',tie='db994f',king='be5226',walk='ce955f',deck='deaa68')
    path = OUT/'hallstatt_salz.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.63,-.71],[9,22,0],139,None),
             ('interior',[-1,.46,-.52],[1,22,-7],16,None),
             ('section',[0,0,-1],[8,24,-7],101,None),
             ('joinery',[.88,.65,-.46],[0,1.15,0],6.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z+7)<6.2)&(abs(x)<14)&~np.isin(roles,['shake','copper','rafter','king','tie'])
        if i==2:
            return (z>=-7.1)&(z<-.9)&~np.isin(roles,['walk','guard'])
        if i==3:
            tri[:] = (tri-[0,20,-7])@np.array(grade(-7))[:3,:3]
            keep = np.isin(roles,['rack','dog','yoke'])&(abs(tri[:,:,0]).max(1)<.76)&(abs(z+7)<3)
            tri[keep&(roles=='dog'),:,1] += 1.95
            tri[keep&(roles=='yoke'),:,1] += .38
            return keep
        return np.ones(len(tri),bool)
    compare('hallstatt_salz',tri,rgb,views,filters)


if __name__=='__main__':
    main()
