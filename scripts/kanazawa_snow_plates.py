"""python -m scripts.kanazawa_snow_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_snow import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket='177476',horn='d36527',key='ffbd19',stay='eda848',lake='537888',
                  snow='e5f1fc',bell='ffc831',paper='ffdda4',pillar='aa3716',gold='fdb72a',
                  rail='a33626',mast='864020',masu='e68533',taruki='b53a17')
    path = OUT/'kanazawa_snow.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.27,.63,-1],[0,10,0],132,None),
             ('interior',[.7,.33,-1],[0,7,0],36,None),
             ('section',[.01,.02,-1],[0,22,0],51,None),
             ('joinery',[1,.55,.44],[0,43.85,2.9],3.9,None)]
    x,y,z = tri.mean(1).T.copy()
    az = np.abs(np.arctan2(x,z))
    def filters(i):
        if i==1:
            return (x*x+z*z<17**2)&(y<17)&(z>.65*x-4)&(roles!="mast")&~np.isin(roles,['snow','kawara','stay'])
        if i==2:
            return (abs(x)<18)&(abs(z)<2.1)
        if i==3:
            keep = np.isin(roles,['socket','horn','key','seat'])&(y>42)&(az<np.pi/36)
            tri[(roles=='horn')&(az<np.pi/36)] += [0,0,1.13]
            tri[(roles=='key')&(az<np.pi/36)] += [0,1.13,0]
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_snow',tri,rgb,views,filters)


if __name__=='__main__':
    main()
