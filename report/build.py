from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np,pandas as pd,textwrap
from PIL import Image
R=Path('results')
D=R/'final'
def read(f):return pd.read_csv(R/f)
pdf=PdfPages("report/ClearDoc_Final_Report.pdf")
ink="#132c43"; teal="#007974"; orange="#bb531c"
def txt(x,y,t,size=11,c=ink,b=False):
    f.text(x,1-y,t,fontsize=size,color=c,va="top",weight="bold" if b else "normal",linespacing=1.4)
def page(n,title,kicker):
    global f, page_number;page_number=n
    f=plt.figure(figsize=(8.27,11.69))
    txt(.07,.045,"CLEARDOC      /     DIGITAL IMAGE PROCESSING                                      %02d    /    09"%n,10,teal,True)
    txt(.07,.095,title,21,ink,True)
    txt(.07,.145,kicker,11,teal,True)
    txt(.07,.953,"AN-NAJAH NATIONAL UNIVERSITY      /      COMPUTER ENGINEERING                                  2026",8,ink)
def para(y,t):
    txt(.07,y,textwrap.fill(t,94),10.4)
def ax(x,y,w,h):return f.add_axes([x,1-y-h,w,h])
def pic(a,x,y,w,h,title=""):
    z=ax(x,y,w,h);z.imshow(a,cmap="gray",vmin=0,vmax=255);z.axis("off");z.set_title(title,fontsize=9,color=ink)
def table(y,cols,rows,h=.035,widths=None):
    z=ax(.07,y,.86,(len(rows)+1)*h);z.axis('off')
    t=z.table(cellText=rows,colLabels=cols,bbox=[0,0,1,1],cellLoc='center',colWidths=widths)
    t.auto_set_font_size(False);t.set_fontsize(9)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor("white");c.set_facecolor(ink if i==0 else "#e6f3f1" if i%2 else "#f3f6f9")
        c.get_text().set_color("white" if not i else ink)
def end():
    pdf.savefig(f,dpi=170);plt.close(f)
def img(p):return np.array(Image.open(p).convert('L'))
def pair(case):
    return [img(D/'controlled/002_001'/case/(s+'.png')) for s in ['input','output']]
page(1,"ClearDoc","Robust Image Enhancement and Restoration System")
# Arabic presentation forms in visual order for Matplotlib.
# صلاح جمعة 12112981 / ضياء عيد 12240098
for x,name,number in [(.07,"ﺔﻌﻤﺟ ﺡﻼﺻ","12112981"),(.52,"ﺪﻴﻋ ءﺎﻴﺿ","12240098")]:
    f.add_artist(plt.Rectangle((x,.778),.405,.045,transform=f.transFigure,color="#e6f3f1",zorder=-1))
    txt(x+.019,.192,number,10,teal,True)
    f.text(x+.384,.801,name,fontsize=14,ha="right",va="center",color=ink,fontfamily="DejaVu Sans")
a,b=pair('salt_pepper')
for x,v,t in [(.07,a,'5% impulse noise'),(.515,b,'Median filter, 3 × 3')]:
    pic(v[120:390,180:610],x,.26,.415,.19,t)
txt(.07,.485,"What changed on unseen documents?",15,teal,True)
para(.535,"ClearDoc processes 8-bit grayscale documents. The user selects a known degradation or constructs an ordered sequence. The system applies classical transforms and filters, then exports intermediate images, measurements and the final PNG.")
para(.635,"Across 54 controlled cases on six unseen documents, mean SSIM rose from 0.563 to 0.840. Mean PSNR increased from 15.78 to 23.72 dB. The average processing time was 44.7 ms per case. These results assume the user selected the correct preset.")
para(.74,"The two real shadow pairs that passed an alignment check both lost structural similarity. Global brightening also lifted already bright paper and reduced ink contrast. For this reason, the interface shows a preview and lets the user adjust processing manually.")
para(.85,"The evaluation unit is a document. Nine corruptions of the same page share content and cannot be treated as nine independent documents.")
end()
page(2,"Dataset and pixel analysis","20 development sources   /   10 held-out sources   /   8 additional paired captures")
table(.19,["Split","Clean pages","Unpaired real","Extra shadow pairs","Files"],[["Development",12,8,5,25],["Held out",6,4,3,13]],.036)
# Counts below follow the manifest rather than archive order.
para(.34,"The OSR collection provides clean documents, paired shadow captures and natural photographs. The manifest records archive, filename, source ID and available reference. No document ID crosses splits. Synthetic derivatives are excluded from the source count.")
para(.45,"For each test page, the generator uses seed 8000 plus its sorted zero-based index. Separate random streams use offsets of 1000, 2000, 3000 and 4000 for impulse noise and the three mixed cases. Inputs are rounded and clipped to the 8-bit range.")
table(.56,["Controlled input","Generation parameter"],[
["Gaussian / impulse","Noise SD 20 gray levels / impulse fraction 0.05"],
["Blur / uneven light","7 × 7 Gaussian, SD 1.5 / horizontal strength 0.65"],
["Dim / low contrast","Scale by 0.4 / scale deviations from mean by 0.4"],
["Dim or blurred + noise","Apply base degradation, then Gaussian SD 15"],
["Low contrast + impulses","Reduce contrast, then apply 5% impulses"]],.032,[.35,.65])
para(.79,"On development page 001_001, the 544 × 960 array spans 1 to 250. At row 272, column 480, the center value is 172. Its right neighbor (171) belongs to N4 and N8. Its lower-right neighbor (173) belongs only to N8. Neither pair is adjacent for the accepted intensity range 0–127 because the center lies outside it.")
end()
page(3,"Contrast and illumination","Development study   /   A wider histogram can still give a worse reconstruction")
a,b=pair("low_contrast")
for x,v,t in [(.07,a,"Low contrast"),(.52,b,"After stretching")]:
    pic(v,x,.2,.405,.17,t)
    z=ax(x+.045,.395,.345,.12)
    z.plot(np.arange(256),np.bincount(v.ravel(),minlength=256)/v.size,color=teal,lw=1)
    z.set(xlim=(0,255),xlabel="Gray level",ylabel="Fraction");z.tick_params(labelsize=8)
para(.575,"The example above uses test page 002_001. The table below uses the separate development protocol in experiment 03. Values are mean PSNR in dB. Gamma maps normalized intensity r to r raised to a power. Stretching maps the observed endpoints to 0 and 255.")
table(.675,["Condition","Input","Stretch","Gamma","Equalize"],[["Low contrast",14.03,35.61,"17.42 (0.7)",12.24],["Uneven light",11.31,13.05,"17.87 (0.5)",9.98]],.032)
para(.805,"Manual equalization maps the cumulative count after subtracting its first nonzero value to 0–255. A constant page stays unchanged. The maximum difference from OpenCV was zero. Equalization expanded small variations in dominant paper tones, moving the result away from the reference in both tests.")
end()
page(4,"Spatial filtering","Development study   /   Smoothing trades small text detail for noise suppression")
para(.19,"The NumPy convolution flips the kernel on both axes, reflects the input at its border and sums weighted neighborhoods. The median uses replicated borders. On a patch of eight pixels at 180 and one at 0, the mean is 160 and the median remains 180.")
d=read("spatial/spatial_summary.csv")
rows=[]
for noise in ['gaussian_noise','salt_pepper']:
 for method in ['Mean','Median','Gaussian']:
    t=d[(d.noise_type==noise)&(d['filter']==method)].sort_values('kernel_size')
    rows.append([noise.split('_')[0].title() if noise=='gaussian_noise' else 'Impulse',method]+[f"{v:.3f}" for v in t.SSIM])
table(.30,["Noise","Filter","3 × 3","5 × 5","7 × 7","9 × 9"],rows,.033)
para(.57,"Mean SSIM by kernel width is shown above. The 3 × 3 median removed sparse impulses while preserving thin strokes. For Gaussian noise, increasing the Gaussian window from 3 to 5 raised SSIM from 0.713 to 0.729 but reduced edge similarity from 0.846 to 0.721 in this sweep.")
para(.69,"Edge similarity averages 2ab / (a² + b²) with a small stabilizer over reference Sobel magnitudes above 20. It measures gradient strength, so an incorrect edge orientation can still receive a high score.")
para(.80,"Mean and median outputs matched OpenCV at every tested width. The Gaussian comparison differed by at most one gray level, consistent with rounding. Width sweeps and the fixed SD 1.0 preset are separate experiments.")
end()
page(5,"Frequency filtering","Development study   /   Cutoff controls which stroke details survive")
a=pair('gaussian_noise')[0]
u=np.fft.fftshift(np.fft.fft2(a))
y,x=np.indices(a.shape)
r=np.hypot(y-a.shape[0]//2,x-a.shape[1]//2)
for i,(t,v) in enumerate([("Noisy input",u),("Low pass, D = 100",u*np.exp(-r*r/20000)),("High pass, D = 50",u*(1-np.exp(-r*r/5000)))]):
    pic(255*np.log1p(abs(v))/np.log1p(abs(u).max()),.07+i*.294,.205,.274,.12,t)
para(.345,"Centered log magnitudes above share one display scale (test example 002_001). Multiply the centered FFT by a radial mask and invert the shift and transform. Low pass attenuates fine structure. Adding a scaled high-pass residual enhances strokes and can amplify noise.")
table(.45,["Gaussian cutoff (bins)","PSNR (dB)","SSIM","Edge score","ms"],[[10,16.62,.529,.154,64.1],[30,17.71,.563,.373,64.7],[50,18.74,.638,.501,58.2],[100,21.93,.732,.751,65.2],[150,24.48,.702,.858,52.4]],.031)
para(.67,"For Gaussian noise, cutoff 100 gave higher SSIM than 150 despite lower PSNR. The spatial Gaussian 3 × 3 took 22.0 ms and the 9 × 9 took 157.6 ms in the same timing study. The faster approach depends on window size and implementation.")
para(.79,"At cutoff 30, a sharp ideal mask produced 9.02% step-edge overshoot. A Gaussian mask produced 0.00%. Butterworth orders 2, 4 and 8 produced 3.32%, 6.85% and 8.39%. Abrupt spectral transitions create oscillating spatial responses around text.")
end()
page(6,"Choosing the processing order","Development study   /   Select by mean SSIM and keep the input as a baseline")
para(.20,"Experiment 07 compared 38 configurations and nine unprocessed baselines on each of 12 pages. We froze one preset for each known condition in experiments/frozen.json before scoring the held-out pages. Preset selection requires user input.")
table(.31,["Mixed input","First order","SSIM","Reverse","SSIM"],[
["Dim + noise","Gamma then smooth",.636,"Smooth then gamma",.619],
["Contrast + impulses","Median then stretch",.825,"Stretch then median",.771],
["Blur + noise","Sharpen then smooth",.575,"Smooth then sharpen",.569]],.038,[.225,.275,.09,.315,.095])
para(.50,"Outliers at 0 and 255 can occupy both endpoints and make stretching ineffective. A median filter first removes many of these impulses. For noisy blur, Gaussian smoothing alone scored 0.645, higher than both two-step orders.")
txt(.07,.615,"Three permutations on identical degraded pages",13,teal,True)
table(.66,["Order on noisy low contrast","Mean SSIM"],[
["Median → stretch → Laplacian (frozen)",.8300],
["Stretch → median → Laplacian",.8018],
["Median → Laplacian → stretch",.8380]],.032,[.70,.30])
para(.825,"The supplementary check held the median window (3 × 3), Laplacian gain (0.25) and connectivity (4) fixed. The last order gained 0.008 over the frozen choice. We retained the earlier selection to avoid changing the evaluation protocol.")
end()
page(7,"Held-out performance","Six reference documents   /   Mean per-image scores   /   No parameter tuning")
df=read('final/means.csv')
names=['Blur','Gaussian noise','Low contrast','Low light','Blur + noise','Contrast + impulses','Dim + noise','Impulse noise','Uneven light']
methods=['Laplacian 8, 0.5','Gaussian 5, SD 1','Stretch','Stretch','Gaussian 5, SD 1','Median, stretch, Lap.','Gamma, Gaussian 3','Median 3','Gamma 0.5']
rows=[]
for n,m,(_,v) in zip(names,methods,df.sort_values('case').iterrows()):
    rows.append([n,m,f"{v.input_PSNR_dB:.1f} / {v.PSNR_dB:.1f}",f"{v.input_SSIM:.3f} / {v.SSIM:.3f}",f"{v.ms:.1f}"])
table(.20,['Condition','Frozen filter','dB in / out','SSIM in / out','ms'],rows,.031,[.225,.26,.17,.235,.11])
para(.535,"All 54 cases gained SSIM. Seven lost PSNR. Mean MSE fell from 3645.83 to 792.14 gray levels squared. PSNR is 10 log10(255² / MSE) per image. SSIM uses uniform 7 × 7 windows, sample covariance and range 255. Scores are averaged after computation.")
para(.65,"Filtering took 45.2 ms at the median. Including preparation and quality measurement, mean pipeline time rose to 378.6 ms. Timings exclude file I/O. Gamma here uses exponent 0.5. The dim plus noise preset uses Gaussian SD 1 after gamma.")
for i,(t,v) in enumerate(zip(['Noisy blur','After Gaussian','Clean reference'],pair('noisy_blur')+[img('dataset/testing/clean/002_001.jpg')])):
    pic(v[150:310,180:460],.07+.294*i,.782,.27,.12,t)
txt(.07,.91,"Smoothing reduces speckle but leaves blurred character boundaries.",9,teal,True)
end()
page(8,"Real shadows and limitations","Visual criteria   /   Stroke continuity, paper uniformity and visible shadow boundaries")
for i,n in enumerate(['Test002','Test020']):
    for j,v in enumerate([img('dataset/testing/real_degraded/'+n+'.jpg'),img(D/('real_'+n+'.jpg.png'))]):
        pic(v,.07+(.215*i)+(.43*j),.205,.20,.169,n+('   input' if not j else '   gamma 0.5'))
para(.405,"Test002 retains a diagonal shadow and Test020 retains a hand outline. Text is brighter but faint strokes lose contrast. Test005 still has a soft dark band and Test013 retains a hard light boundary. These four photos have no reference. Global gamma cannot estimate a local illumination field.")
para(.53,"For three extra shadow pairs we tracked up to 500 corners with Lucas–Kanade flow. We required at least 50 tracked points and a 90th percentile displacement below one pixel. This diagnostic can reject ambiguous matches. Pair 009_005 failed (121 px) and was excluded from scoring.")
table(.65,["Pair","Displacement","PSNR in / out","SSIM in / out"],[["002_001","0.35 px","22.08 / 15.29","0.913 / 0.882"],["007_012","0.04 px","21.34 / 17.73","0.958 / 0.936"]],.033)
para(.775,"Both pairs lost quality. Users should inspect faint strokes before saving. The small document sample and known degradation labels limit generalization. Sharpening cannot recover text that the capture no longer resolves.")
txt(.07,.874,"Sources   Wang & Chen (2020), Sensors, doi.org/10.3390/s20236929 • OSR dataset",9,teal,True)
txt(.07,.899,"Wang et al. (2004), Image quality assessment, doi.org/10.1109/TIP.2003.819861",9)
end()
page(9,"Individual contributions","Team responsibilities and use of AI assistance")
for y,name,number in [(.215,"ﺔﻌﻤﺟ ﺡﻼﺻ","12112981"),(.405,"ﺪﻴﻋ ءﺎﻴﺿ","12240098")]:
    txt(.07,y,number+"     /     50%",12,teal,True)
    f.text(.93,1-y,name,fontsize=14,ha="right",va="top",color=ink,fontfamily="DejaVu Sans")
para(.265,'Experiments 01–04 cover dataset selection, source documentation, image loading and controlled degradation. They also cover pixel analysis, intensity transformations, histogram equalization and spatial filtering, including comparisons with OpenCV and tests of how kernel size affects text edges.')
para(.455,'Experiments 05–08 cover frequency filtering, quality metrics and the integration of processing stages. Responsibilities include the Streamlit interface, testing the order of operations, evaluating unseen documents and analyzing failures on real shadow images.')
txt(.07,.59,"Shared responsibilities",13,teal,True)
para(.637,'Both students share responsibility for reviewing the results, preparing the report and explaining the complete processing pipeline. The percentages represent the agreed split of responsibilities.')
txt(.07,.74,"AI assistance",13,teal,True)
para(.785,'OpenAI ChatGPT and Codex assisted with dataset sourcing and organization, generated substantial Python code for processing, tests, experiments and the interface, helped debug execution, and prepared the held-out evaluation, report and submission package. The evaluation assistant executed the final scripts against the supplied data. No learned model is used to enhance images at runtime.')
end()
pdf.close()


