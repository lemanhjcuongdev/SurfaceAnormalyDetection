from __future__ import annotations

# Superseded on 10 December 2026 (D-242): these redrawn figures differed from the Vietnamese ones in colours, layout
# and content. The English figures are now made from the Vietnamese originals.
raise SystemExit("superseded: use make_english_figures.py and make_english_interface_figure.py (D-242)")

from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4\ARTICLE\figures")
OUT = ROOT / "en"
COLOR = "#2f557f"
FILL = "#edf3fa"
TEXT = "#1f3550"
GREY = "#777f88"
ORANGE = "#b5651d"
plt.rcParams.update({"font.family": "Arial", "font.size": 9})


def box(ax, x, y, w, h, label, dashed=False, size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=FILL, edgecolor=COLOR, linewidth=1.2,
                                linestyle="--" if dashed else "-"))
    ax.text(x + w/2, y + h/2, label, ha="center", va="center", color=TEXT,
            fontsize=size, linespacing=1.15)


def arrow(ax, p0, p1, dashed=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 color=COLOR, linewidth=1.2,
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def figure3_1():
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(0, 15); ax.set_ylim(0, 8); ax.axis("off")
    xs = [0.2, 3.1, 6.0, 8.9, 11.8]; w = 2.6
    ax.text(6.0, 7.65, "Offline preparation (before operation)", fontsize=9,
            fontweight="bold", color=TEXT)
    box(ax, 6.0, 6.3, w, .9, "OK images for model\nfitting", True)
    box(ax, 8.9, 6.3, w, .9, "OK calibration images:\nq90 and q95", True)
    ax.text(.2, 5.25, "Proposed operation", fontsize=9, fontweight="bold", color=TEXT)
    labels = ["Part after painting", "Capture surface region\nwith fixed camera;\ncrop ROI",
              "Model score and\nanomaly map", "Color-group gate\nand four-state\nrecommendation",
              "Inspector reviews\nmap and confirms"]
    for x, label in zip(xs, labels): box(ax, x, 3.65, w, 1.25, label, size=7.7)
    for a, b in zip(xs, xs[1:]): arrow(ax, (a+w, 4.28), (b, 4.28))
    arrow(ax, (7.3, 6.3), (7.3, 4.9), True)
    arrow(ax, (10.2, 6.3), (10.2, 4.9), True)
    box(ax, 8.9, 1.75, w, 1.05, "Trace record:\nimage, score,\nrecommendation", size=7.4)
    box(ax, 11.8, 1.75, w, 1.05, "OK: continue\nNG: follow quality\nprocedure", size=7.4)
    arrow(ax, (13.1, 3.65), (13.1, 2.8))
    arrow(ax, (12.0, 3.65), (11.4, 2.8))
    arrow(ax, (10.2, 3.65), (10.2, 2.8))
    ax.text(.2, .72, "NG images are not used for model fitting or threshold calibration. NG images outside the test fold\n"
            "are used only for configuration selection. The factory quality-control process was not studied.",
            fontsize=7.4, color=GREY)
    fig.savefig(OUT / "figure3_1_inspection_workflow.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure3_2():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4.5), gridspec_kw={"width_ratios":[1.35,1]})
    ax.set_xlim(-15, 16); ax.set_ylim(-3.5, 31); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-15, 30, "(a) Side view", fontsize=10, fontweight="bold", color=TEXT)
    ax.plot([-15,15],[29.5,29.5], color=GREY, lw=1)
    ax.add_patch(Rectangle((-14,28.1),6,1.2,facecolor="#fff6d6",edgecolor=COLOR,lw=1))
    ax.text(-14.8,27.6,"Ceiling light,\n~5000 K",va="top",fontsize=7,color=TEXT)
    ax.add_patch(Rectangle((-15,-1),30,1,facecolor="#e4e6e9",edgecolor=GREY,lw=.8))
    ax.add_patch(Rectangle((-7,0),14,1.5,facecolor="#cfd8e3",edgecolor=COLOR,lw=1))
    ax.text(0,-2.5,"Painted specimen on table",ha="center",fontsize=7,color=TEXT)
    d=20; cy=21.5
    ax.plot([13,13],[0,cy+1.3],color=COLOR,lw=2)
    ax.plot([13,3.6],[cy+1.3,cy+1.3],color=COLOR,lw=2)
    ax.text(9,9,"Fixed\nstand",fontsize=7,color=TEXT)
    ax.add_patch(Rectangle((-3.4,cy),6.8,.9,facecolor="#33475b",edgecolor="black",lw=.8))
    ax.text(-3.8,cy+2.4,"Galaxy S23+, 3× telephoto,\n2 s timer; one image per capture",fontsize=6.7,color=TEXT)
    half=8
    for s in (-1,1):
        ax.plot([0,s*half],[cy,1.5],color=COLOR,lw=.8,ls=":")
    ax.plot([0,0],[cy,1.5],color=COLOR,lw=1,ls="--")
    ax.plot([0,d*math.tan(math.radians(4))],[cy,1.5],color=ORANGE,lw=1,ls="--")
    ax.text(2.0,15.5,"Camera axis tilted\nby a few degrees",fontsize=6.5,color=ORANGE)
    ax.add_patch(Rectangle((2.2,1.5),2.6,.3,facecolor="#555b63",alpha=.55,edgecolor="none"))
    ax.annotate("phone shadow",xy=(4.4,1.75),xytext=(5.0,5.3),fontsize=6.5,color=GREY,
                arrowprops=dict(arrowstyle="-",color=GREY,lw=.6))
    ax.annotate("",xy=(-8,1.5),xytext=(-8,cy),arrowprops=dict(arrowstyle="<->",color=TEXT,lw=1))
    ax.text(-14.8,11.2,"~20 cm\n(estimated)",fontsize=7,color=TEXT,va="center")
    bx.set_xlim(-.5,4.6); bx.set_ylim(-1.5,4.4); bx.set_aspect("equal"); bx.axis("off")
    bx.text(-.4,4.05,"(b) Image frame and fixed ROI",fontsize=9.5,fontweight="bold",color=TEXT)
    fw,fh=3,4
    bx.add_patch(Rectangle((0,0),fw,fh,facecolor="#e4e6e9",edgecolor=TEXT,lw=1))
    bx.add_patch(Rectangle((0,fh*(1-1957/4000)),fw,fh*1957/4000,facecolor=FILL,edgecolor=COLOR,lw=1.5))
    bx.text(1.5,2.95,"Fixed ROI\nx = 0, y = 0\n3000 × 1957 px",ha="center",va="center",fontsize=8,color=TEXT)
    bx.text(1.5,.8,"Outside ROI\n(phone shadow)",ha="center",va="center",fontsize=7.2,color=GREY)
    bx.annotate("",xy=(0,-.2),xytext=(fw,-.2),arrowprops=dict(arrowstyle="<->",color=TEXT,lw=.8))
    bx.text(1.5,-.45,"3000 px ≈ 7.5 cm",ha="center",va="top",fontsize=7,color=TEXT)
    bx.annotate("",xy=(3.25,0),xytext=(3.25,4),arrowprops=dict(arrowstyle="<->",color=TEXT,lw=.8))
    bx.text(3.45,2,"4000 px\n≈ 10 cm",va="center",fontsize=7,color=TEXT)
    bx.text(-.45,-1.25,"Approximate dimensions from 20 cm distance\nand 69 mm equivalent focal length.",
            fontsize=6.5,color=GREY,va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "figure3_2_capture_setup.png",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def figure4_1():
    fig, ax = plt.subplots(figsize=(9.2,5.2))
    ax.set_xlim(0,15.2); ax.set_ylim(0,9); ax.axis("off")
    xs=[.1,3.15,6.2,9.25,12.3]; w=2.65; h=1.35
    ax.text(.1,8.6,"Offline preparation for each fold (OK images only; test images excluded)",
            fontsize=8.5,fontweight="bold",color=TEXT)
    top=["OK fitting images\n(three folds),\nfixed ROI","Frozen backbone:\nWideResNet50-2,\nlayer2 and layer3",
         "Feature memory bank,\n10% coreset","Enrolled-color OK\ncalibration images","Fold thresholds:\n95th and 90th\npercentiles (q95, q90)"]
    for x,t in zip(xs,top): box(ax,x,6.9,w,h,t,True,7.1)
    for i in (0,1,3): arrow(ax,(xs[i]+w,7.58),(xs[i+1],7.58),True)
    ax.text(.1,6.25,"Score one image",fontsize=8.5,fontweight="bold",color=TEXT)
    mid=["Image and metadata\n(color group,\nsession)","Apply EXIF rotation,\ncrop fixed ROI, resize\nto 256 × 256 or\n336 × 512",
         "Nearest OK neighbors\nin feature bank:\ncell-score grid","Aggregate image score:\nmaximum, top-cell\nmean, or percentile","Color-group gate;\ncompare score with\nboth fold thresholds"]
    for x,t in zip(xs,mid): box(ax,x,4.55,w,h,t,size=7.1)
    for a,b in zip(xs,xs[1:]): arrow(ax,(a+w,5.22),(b,5.22))
    arrow(ax,(xs[2]+w/2,6.9),(xs[2]+w/2,5.9),True)
    arrow(ax,(xs[4]+w/2,6.9),(xs[4]+w/2,5.9),True)
    ax.text(.1,3.9,"Outputs",fontsize=8.5,fontweight="bold",color=TEXT)
    bottom=[(12.3,"Recommendation:\npass, review, NG alert,\nor route to inspector"),
            (9.25,"Grid map over image;\nhighest-scoring cell\nmarked"),
            (6.2,"Inspector confirms\nOK or NG and adds\noptional note"),
            (3.15,"Local trace log:\nhash, threshold,\nscore, decision")]
    for x,t in bottom: box(ax,x,1.95,w,1.35,t,size=7.1)
    arrow(ax,(13.62,4.55),(13.62,3.3))
    for i in (4,3,2): arrow(ax,(xs[i],2.62),(xs[i-1]+w,2.62))
    ax.text(.1,.55,"Solid arrows: one-image processing. Dashed arrows: offline preparation. NG images outside the test fold are used only\n"
            "to select input size and score aggregation; they are not used for fitting or threshold calibration.",
            fontsize=7.1,color=GREY)
    fig.savefig(OUT / "figure4_1_pipeline.png",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def figure7_1():
    fig,ax=plt.subplots(figsize=(9.2,5.2))
    ax.set_xlim(0,15); ax.set_ylim(0,9.5); ax.axis("off")
    ax.add_patch(Rectangle((2.9,.95),11.9,7.35,fill=False,edgecolor=GREY,lw=1,ls="--"))
    ax.text(3.1,8.5,"One on-premise computer (127.0.0.1); no external data transfer",
            fontsize=8.5,fontweight="bold",color=TEXT)
    w=2.55; h=1.18
    x=[.05,3.15,6.15,9.15,12.15]
    top=["JPEG image: file or\nfixed live camera","Web interface:\nselect color group,\nupload image","HTTP API:\nreceive image and\ncheck color group","Preprocess: EXIF\nrotation, ROI crop,\n336 × 512","PatchCore: 42 × 64\ngrid, p99 score"]
    for xx,t in zip(x,top): box(ax,xx,6.55,w,h,t,size=7.1)
    for a,b in zip(x,x[1:]): arrow(ax,(a+w,7.14),(b,7.14))
    bot=[(12.15,"Color-group gate\nand q90/q95:\nfour recommendations"),
         (9.15,"Suspicious-region\nmap; maximum cell\noutlined in white"),
         (6.15,"Interface result:\nscore, thresholds,\nmap, recommendation"),
         (3.15,"Inspector confirms\nOK/NG and adds\nnote")]
    for xx,t in bot: box(ax,xx,4.15,w,1.18,t,size=7.1)
    arrow(ax,(13.42,6.55),(13.42,5.33))
    for i in (3,2,1): arrow(ax,(x[i],4.74),(x[i-1]+w,4.74))
    box(ax,6.15,1.5,5.6,1.35,"Local SQLite trace: image SHA-256, model, thresholds, score,\nrecommendation, step timings, inspector confirmation",size=7)
    box(ax,12.15,1.5,w,1.35,"Local output-image\nfolder",size=7.2)
    arrow(ax,(7.4,4.15),(7.4,2.85)); arrow(ax,(4.3,4.15),(6.5,2.85)); arrow(ax,(10.4,4.15),(13,2.85))
    box(ax,.05,1.5,w,1.35,"Offline preparation:\nfeature bank from OK;\nthresholds from OK\ncalibration",True,7.1)
    ax.text(.05,.45,"Recommendations: pass (score ≤ q90), review (q90 < score ≤ q95), NG alert (score > q95),\n"
            "or route to inspector (out-of-group color). The inspector makes the final decision.",
            fontsize=7.1,color=GREY)
    fig.savefig(OUT / "figure7_1_architecture.png",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def font(size):
    candidates=[r"C:\Windows\Fonts\arial.ttf",r"C:\Windows\Fonts\segoeui.ttf"]
    for p in candidates:
        try: return ImageFont.truetype(p,size)
        except OSError: pass
    return ImageFont.load_default()


def english_localization():
    src=Image.open(ROOT/"hinh6_1_dinh_vi.png").convert("RGB")
    d=ImageDraw.Draw(src)
    W,H=src.size
    left=250
    d.rectangle((0,0,left,H),fill="white")
    # Replace Vietnamese column headings while preserving the three evidence panels.
    d.rectangle((left,0,W,32),fill="white")
    fhead=font(18)
    col=[(250,650),(657,1059),(1065,1467)]
    headers=["ROI image","Defect mask","Anomaly grid (336 × 512)"]
    for (x0,x1),t in zip(col,headers):
        d.text(((x0+x1)/2,5),t,font=fhead,fill="black",anchor="ma")
    rows=[
      ("S08-20261029_201051","S08 · M33 · NG","Scratch","Score 49.2 / threshold 40.4","Alert: yes"),
      ("S09-20261030_194657","S09 · M33 · NG","Stain/spot","Score 42.5 / threshold 40.4","Alert: yes"),
      ("S08-20261029_195653","S08 · M30 · NG","Multiple defects","Score 49.6 / threshold 49.9","Alert: no"),
      ("S08-20261029_195059","S08 · M29 · NG","Writing/drawing","Score 47.7 / threshold 60.7","Alert: no"),
      ("S08-20261029_200551","S08 · M31 · OK","Type not recorded","Score 37.1 / threshold 49.9","Alert: no")
    ]
    ys=[42,312,580,850,1120]
    f=font(16)
    for y,lines in zip(ys,rows):
        for j,line in enumerate(lines): d.text((8,y+j*25),line,font=f,fill="black")
    src.save(OUT/"figure6_1_localization.png",optimize=True)


def english_failure_cases():
    src=Image.open(ROOT/"hinh6_2_ca_loi.png").convert("RGB")
    d=ImageDraw.Draw(src)
    W,H=src.size
    # The original six panels place labels above each image pair. Replace only those text bands.
    bands=[(0,162),(435,563),(835,970)]
    for y0,y1 in bands: d.rectangle((0,y0,W,y1),fill="white")
    cases=[
      ("Missed NG; lowest score relative to threshold","S05-R003","S05 · M14 · NG · Type not recorded","Score 33.5 / q95 60.7 · Alert: no"),
      ("Missed NG; lowest score relative to threshold","S05-R008","S05 · M14 · NG · Type not recorded","Score 40.0 / q95 60.7 · Alert: no"),
      ("Missed NG; closest to threshold","S08-20261029_195653","S08 · M30 · NG · Multiple defects","Score 49.6 / q95 49.9 · Alert: no"),
      ("Missed NG; closest to threshold","S07-20261023_200410","S07 · M26 · NG · Scratch","Score 39.7 / q95 40.4 · Alert: no"),
      ("False alarm; highest score-to-threshold ratio","S07-20261023_193107","S07 · M23 · OK · Type not recorded","Score 68.8 / q95 40.4 · Alert: yes"),
      ("False alarm; highest score-to-threshold ratio","S07-20261023_195514","S07 · M25 · OK · Type not recorded","Score 59.9 / q95 37.4 · Alert: yes")
    ]
    f1=font(17); f2=font(15)
    panel_x=[8,836]; row_y=[5,440,840]
    bands_top=[0,435,835]
    for i,(heading,image_id,meta,score) in enumerate(cases):
        x=panel_x[i%2]; y=row_y[i//2]
        d.text((x,y),heading,font=f1,fill="black")
        d.text((x,y+29),image_id,font=f2,fill="black")
        d.text((x,y+52),meta,font=f2,fill="black")
        d.text((x,y+75),score,font=f2,fill="black")
    src.save(OUT/"figure6_3_failure_cases.png",optimize=True)


def english_interface():
    # Redrawn mock-up based on the prototype layout; the input is explicitly synthetic.
    fig = plt.figure(figsize=(11.5, 7.4), facecolor="#f4f6f9")
    fig.text(.04,.95,"Painted-surface inspection — on-premise prototype",fontsize=15,
             fontweight="bold",color="#172b4d")
    fig.text(.04,.915,"Frozen PatchCore model · 336 × 512 · local processing only",
             fontsize=9,color="#52657a")
    ax = fig.add_axes([.035,.08,.93,.79]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
    def panel(x,y,w,h,title):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.6,rounding_size=1.2",
                                    facecolor="white",edgecolor="#d7dde5",linewidth=1))
        ax.text(x+2,y+h-4,title,ha="left",va="top",fontsize=10,fontweight="bold",color="#172b4d")
    panel(1,47,49,48,"1. Image to inspect")
    ax.text(4,86,"[ Live camera ]    [ Image file ]",fontsize=8,color=COLOR)
    ax.text(4,80,"Inspector:  Operator      Color group:  Matte silver",fontsize=7.5,color="#52657a")
    ax.add_patch(FancyBboxPatch((4,53),42,23,boxstyle="round,pad=.2",facecolor="#d9dde2",
                                edgecolor="#b6bec8",linewidth=1))
    ax.plot([18,30],[64,60],color="#20262c",linewidth=3,solid_capstyle="round")
    ax.text(4,49,"Synthetic camera frame; fixed ROI shown.",fontsize=7,color="#52657a")
    panel(52,47,47,48,"2. Result")
    ax.add_patch(FancyBboxPatch((55,78),18,7,boxstyle="round,pad=.3,rounding_size=1.2",
                                facecolor="#c62828",edgecolor="#c62828"))
    ax.text(64,81.5,"NG ALERT",ha="center",va="center",fontsize=9,fontweight="bold",color="white")
    ax.text(76,82,"Score 65.5",fontsize=9,fontweight="bold",color="#172b4d")
    ax.text(76,78,"Review / alert: 36.1 / 37.4",fontsize=7,color="#52657a")
    ax.add_patch(Rectangle((55,56),19,18,facecolor="#b5b8bb",edgecolor="#d7dde5"))
    ax.plot([60,68],[66,63],color="#24282d",linewidth=2.4,solid_capstyle="round")
    ax.text(64.5,54,"ROI",ha="center",fontsize=7,color="#52657a")
    import numpy as np
    yy,xx = np.mgrid[0:70,0:100]
    z = np.exp(-((xx-58)**2/500+(yy-34)**2/180))
    ax.imshow(z,extent=(77,96,56,74),origin="lower",cmap="turbo",vmin=0,vmax=1,aspect="auto",zorder=2)
    ax.add_patch(Rectangle((77,56),19,18,fill=False,edgecolor="#d7dde5",linewidth=1))
    ax.text(86.5,54,"Anomaly map",ha="center",fontsize=7,color="#52657a")
    ax.text(55,50,"Model: run0-R512-p99 · local image trace saved",fontsize=7,color="#52657a")
    panel(1,5,98,38,"3. Inspector confirmation")
    ax.text(5,32,"Notes:  _________________________________________________",fontsize=8,color="#52657a")
    for x,label,fc in [(69,"Confirm OK","#294b72"),(83,"Confirm NG","#ffffff")]:
        ax.add_patch(FancyBboxPatch((x,20),12,8,boxstyle="round,pad=.4,rounding_size=1",
                                    facecolor=fc,edgecolor="#294b72",linewidth=1))
        ax.text(x+6,24,label,ha="center",va="center",fontsize=7,color="white" if x==69 else "#294b72")
    ax.text(5,10,"Mock-up redrawn in English. Input imagery is synthetic; no real-webcam or inspector trial was performed.",
            fontsize=7.5,color=GREY)
    fig.savefig(OUT/"figure7_2_interface.png",dpi=220,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    figure3_1(); figure3_2(); figure4_1(); figure7_1()
    english_localization(); english_failure_cases(); english_interface()
    print("English figures written to",OUT)


if __name__=="__main__":
    main()
