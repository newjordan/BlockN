"""python -m scripts.tirol_salz_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tirol_salz import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jaw='aa542d',ring='208881',feather='ffbb39',sheave='dd802f',
                  salt='fffafa',bin='ce4022',kawara='396a68',rail='df3826',baluster='f8b055',
                  brace='d99f59',cable='202738',stay='c77b42',ridge='ffb63d')
    path = OUT/'tirol_salz.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.61,.48,1],[0,8,0],169,None),
             ('interior',[.56,.57,1],[0,6,0],33,None),
             ('section',[1,0,0],[0,9,0],44,None),
             ('joinery',[.86,.53,1],[0,7,3],5.5,None)]
    x,y,z = tri.mean(1).T
    ropes = roles=="cable"
    original = tri[ropes].copy()
    def filters(i):
        if i==1:
            delta = np.clip(original[:,:,0],-16,16)-original[:,:,0]
            tri[ropes,:,0] += delta
            tri[ropes,:,1] += .25*delta
            return (ropes & (abs(z)<5)) | (abs(x)<17)&(abs(z)<5)&(y<14)&(y>=-.25)&~np.isin(roles,['hashira','kusabi'])
        if i==2:
            tri[ropes] = original
            return (abs(x)<2) & ~ropes
        if i==3:
            keep = (abs(x)<2)&(abs(z-3)<1.3)&np.isin(roles,['jaw','ring','feather','sheave'])
            tri[keep&(roles=='sheave'),:,2] -= 2.05
            for s in (-1,1):
                tri[keep&(roles=='jaw')&(s*(y-7)>0),:,1] += s*.71
                tri[keep&(roles=='ring')&(s*(z-3)>0),:,2] += s*1.04
                tri[keep&(roles=='feather')&(s*(y-7)>0),:,0] += s*.72
            return keep
        return np.ones(len(tri),bool)
    compare('tirol_salz',tri,rgb,views,filters)


if __name__=='__main__':
    main()
