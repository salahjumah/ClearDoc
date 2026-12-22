"""Check real shadow pairs after running experiment 08."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from src.metrics import evaluate_image
from src.image_io import load_image,to_grayscale

def main():
    d=Path("results/final")
    rows=[]
    for path in sorted(Path("dataset/testing/clean").glob("*.jpg")):
        shadow=path.parent.parent/"real_degraded"/path.name
        if not shadow.exists():
            continue
        a,b,c=[to_grayscale(load_image(p)) for p in [path,shadow,d/("real_"+path.name+".png")]]
        points=cv2.goodFeaturesToTrack(a,500,.01,7)
        q,status,_=cv2.calcOpticalFlowPyrLK(a,b,points,None)
        dist=np.linalg.norm((points-q)[status==1],axis=1)
        row=dict(file=path.name,tracked=len(dist),p90_px=np.percentile(dist,90))
        if len(dist)>=50 and row["p90_px"]<1:
            for tag,x in [("input",b),("output",c)]:
                row.update({tag+"_"+k:v for k,v in evaluate_image(a,x).items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(d/"pairs.csv",index=False)

if __name__=="__main__":
    main()
