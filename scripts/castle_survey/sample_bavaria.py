"""Sample official Bavarian airborne returns and DEM along the BlockN plan axes.
Inputs: laser/631_5268.laz and dgm1/631_5268.tif (EPSG:25832, CC BY 4.0).
Output: small local-space crops and per-landmark measurements, no LAZ runtime dependency.
"""
import argparse,json,math
from pathlib import Path
import numpy as np, laspy, rasterio
from pyproj import Transformer
from PIL import Image

# Ridge frame north of east by 24 degrees in true ENU, plus local grid convergence.
ORIGIN=np.array([631615.1191689349,5268603.162263218]);THETA=np.deg2rad(25.291)
ROT=np.array([[np.cos(THETA),-np.sin(THETA)],[np.sin(THETA),np.cos(THETA)]])

def sample(args):
    chunks=[]
    with laspy.open(args.laz) as f:
        for p in f.chunk_iterator(1_000_000):
            e,n=np.asarray(p.x)-ORIGIN[0],np.asarray(p.y)-ORIGIN[1];keep=(np.abs(e)<145)&(np.abs(n)<125)
            if not keep.any():continue
            xy=np.stack([e[keep],n[keep]],1)@ROT;z=np.asarray(p.z)[keep];cl=p.classification[keep];intensity=p.intensity[keep]
            chunks.append(np.c_[xy,z,cl,intensity].astype('f4'))
    data=np.vstack(chunks);np.save(args.out/'returns.npy',data);x,n,h,cl,_=data.T
    print('classes',np.unique(cl,return_counts=True)); print('samples within one metre of features, metres NHN')
    # Tallest ALS returns underestimate narrow finials. Use broad eaves and ridge ridges for the datum fit.
    for name,x0,n0,rad in [('north spire',-49.8,14.8,4),('south spire',-43,-7.1,3.4),('square cap',37,13.4,3.3),('west ridge',-60,1,2),('east ridge',-23,3.1,2),('west eave',-61,-10.9,.65),('east eave',-27,-4.65,.75),('upper court',16,3,2),('lower court',48,2,2),('west loggia',-69,-3,2),('bower ridge',5,-13.5,2)]:
        k=np.hypot(x-x0,n-n0)<rad;print(name,np.round(np.percentile(h[k],[5,25,50,90,99,100]),2))
    # One-metre plan mapped from height returns, no orthophoto used to infer heights.
    size=(172,80); hm=np.full(size,-np.inf);u=np.floor(x+84).astype(int);v=np.floor(n+39).astype(int);k=(u>=0)&(u<size[0])&(v>=0)&(v<size[1]);np.maximum.at(hm,(u[k],v[k]),h[k]);np.save(args.out/'heights.npy',hm)
    im=np.clip((hm.T[::-1]-947)*4,0,255).astype('uint8');Image.fromarray(im).resize((860,400)).save(args.out/'plan-returns.png')
    with rasterio.open(args.dem) as dem:
        ax=np.arange(-150.,151.);xx,nn=np.meshgrid(ax,ax);en=np.stack([xx.ravel(),nn.ravel()],1)@ROT.T+ORIGIN
        raster=dem.read(1);row,col=rasterio.transform.rowcol(dem.transform,en[:,0],en[:,1]);elev=raster[row,col].reshape(xx.shape)
        np.savez_compressed(args.out/'ridge-dem.npz',meters=ax.astype('f4'),elevation=elev)
    print('DEM centre / peak',elev[150,150],elev.max())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('laz',type=Path);p.add_argument('dem',type=Path);p.add_argument('out',type=Path);sample(p.parse_args())
