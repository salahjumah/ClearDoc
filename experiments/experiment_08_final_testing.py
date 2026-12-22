"""Run from the project root using python -m experiments.experiment_08_final_testing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.image_io import load_image, save_image, to_grayscale
from src.pipeline import run_pipeline, get_preset, step
from src.metrics import evaluate_image
from experiments.experiment_07_pipeline import generate_degradations

root = Path(__file__).resolve().parents[1]
out = root / "results/final"
frozen = root / "experiments/frozen.json"

def read(path):
    return to_grayscale(load_image(path))

def main():
    out.mkdir(exist_ok=True, parents=True)
    data = root / "dataset"
    manifest = pd.read_csv(data / "osr_manifest.csv")
    dev = set(manifest[manifest.path.str.contains("/development/")].document_id)
    test = set(manifest[manifest.path.str.contains("/testing/")].document_id)
    assert not dev & test and len(dev)==20 and len(test)==10
    assert all((root/p).is_file() for p in manifest.path)

    # Extra order control: same three operations, same input, same parameters.
    order_rows = []
    ops = get_preset("document_enhancement")
    for i, p in enumerate(sorted((data/"development/clean").glob("*.jpg"))):
        x = read(p)
        y = generate_degradations(x, 42+i)["noisy_low_contrast"]
        for idx in [(0,1,2),(1,0,2),(0,2,1)]:
            steps = [ops[j] for j in idx]
            r = run_pipeline(y,steps,keep_stages=False)
            order_rows.append(dict(image=p.name,order="-".join(s["name"] for s in steps),
                                   **evaluate_image(x,r["enhanced"])))
    pd.DataFrame(order_rows).to_csv(out/"orders.csv",index=False)
    config = json.loads(frozen.read_text(encoding="utf-8"))
    rows = []
    for i,p in enumerate(sorted((data/"testing/clean").glob("*.jpg"))):
        x = read(p)
        for case,y in generate_degradations(x, 8000+i).items():
            r = run_pipeline(y,config[case],reference=x)
            row = dict(file=p.name,case=case,seed=8000+i,ms=r["processing_time_ms"],
                       total_ms=r["total_time_ms"])
            for k in ["MSE","PSNR_dB","SSIM","edge_preservation"]:
                row[k]=r["after"][k]
                row["input_"+k]=r["before"][k]
            rows.append(row)
            folder = out/"controlled"/p.stem/case
            folder.mkdir(parents=True,exist_ok=True)
            save_image(y,folder/"input.png")
            save_image(r["enhanced"],folder/"output.png")
            if i==0:
                for s in r["stages"][:-1]:
                    save_image(s["image"],folder/f"{s['step']}_{s['name']}.png")
    df=pd.DataFrame(rows)
    assert len(df)==54 and np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(out/"scores.csv",index=False)
    df.groupby("case").mean(numeric_only=True).drop(columns="seed").to_csv(out/"means.csv")
    real=[]
    for p in sorted((data/"testing/real_degraded").glob("*.jpg")):
        x=read(p)
        r=run_pipeline(x,config["uneven_illumination"])
        save_image(r["enhanced"],out/("real_"+p.name+".png"))
        real.append(dict(file=p.name,ms=r["processing_time_ms"],height=x.shape[0],width=x.shape[1],
                         before=r["before"]["brightness"],after=r["after"]["brightness"]))
    assert len(real)==7
    pd.DataFrame(real).to_csv(out/"real.csv",index=False)
    print("Completed 54 controlled cases and 7 shadow photographs.")

if __name__=="__main__":
    main()
