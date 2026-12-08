"""Create compact main-paper qualitative composites from frozen prediction caches.

This is display-only reconstruction from cached probabilities; it performs no
model inference, selection tuning, or modification of saved predictions.
"""
from __future__ import annotations
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch, Rectangle

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from generate_qualitative_figures import (COLORS, component_overlay, coords, crop_box,
    fov_mask, load_rgb, prediction, record, selectors, two_d)
from src.models.selector import load_selector_checkpoint
from src.selection.strategies import LearnedBenefitSelector

OUT=ROOT/"outputs/final_figures/main"
SEGMENTATION_CASES=(("ddr","20170506085734414","V4b-only lesion hit"),
                    ("ddr","007-4850-300","High-FP failure"),
                    ("idrid","IDRiD_63","External degradation"))
SELECTION_CASES=(("ddr","007-3873-200"),("ddr","20170517104426637"))

def models():
    model,scaler,meta=load_selector_checkpoint(ROOT/"outputs/selector/selector_best.pt")
    v0=LearnedBenefitSelector(model,scaler,meta["feature_names"])
    model,scaler,meta=load_selector_checkpoint(ROOT/"outputs/selector/expanded_variants/v4b/seed_43/best.pt")
    return v0,LearnedBenefitSelector(model,scaler,meta["feature_names"])

def cache(dataset): return ROOT/("predictions/idrid_test_frozen_cache" if dataset=="idrid" else "predictions/ddr_test_final_frozen")

def values(record_,v0,v4b):
    selected=selectors(record_,v0,v4b,5)
    return selected,{"Coarse":torch.as_tensor(record_["coarse_probs"]),"Patch U-Net":torch.as_tensor(record_["patch_probs"]),
                     "Exhaustive":prediction(record_,None,.5),"Uncertainty":prediction(record_,selected["Uncertainty"],.5),
                     "V4b":prediction(record_,selected["V4b"],.5),"Hybrid":prediction(record_,selected["Hybrid"],.5)}

def inset_thumbnail(ax,rgb,box):
    x0,y0,x1,y1=box; thumb=ax.inset_axes([.02,.02,.27,.27]); thumb.imshow(rgb)
    thumb.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor="white",linewidth=1.4))
    thumb.set_xticks([]); thumb.set_yticks([]); thumb.set_facecolor("black")

def centered_crop(rgb,cx,cy,size=768):
    h,w=rgb.shape[:2]; half=min(size,w,h)//2
    return max(0,cx-half),max(0,cy-half),min(w,cx+half),min(h,cy+half)

def segmentation_crop(image_id,rgb,target,preds):
    """Use the actual V4b-only hit for the purposive V4b comparison case."""
    if image_id != "20170506085734414": return crop_box(rgb,target,preds["Hybrid"])
    truth=np.asarray(two_d(target)>0,dtype=np.uint8); count,labels=cv2.connectedComponents(truth,8)
    v4=np.asarray(two_d(preds["V4b"])>=.5); unc=np.asarray(two_d(preds["Uncertainty"])>=.5); hyb=np.asarray(two_d(preds["Hybrid"])>=.5)
    for label in range(1,count):
        lesion=labels==label
        if np.any(lesion&v4) and not np.any(lesion&unc) and not np.any(lesion&hyb):
            y,x=np.where(lesion); return centered_crop(rgb,int(np.median(x)),int(np.median(y)))
    raise RuntimeError("Expected V4b-only lesion hit was absent from frozen reconstruction")

def segmentation_composite(v0,v4b):
    cols=("Original","GT","Coarse","Patch U-Net","Exhaustive","Uncertainty\n(K=5)","V4b\n(K=5)","Hybrid\n(K=5)")
    fig=plt.figure(figsize=(16.2,7.1)); grid=fig.add_gridspec(3,8,left=.035,right=.995,bottom=.05,top=.89,wspace=.035,hspace=.22)
    for row,(dataset,image_id,case_label) in enumerate(SEGMENTATION_CASES):
        rec=record(cache(dataset),image_id); rgb=load_rgb(dataset,image_id); selected,preds=values(rec,v0,v4b); target=rec["target"]
        # One crop is used for every column in this row.  Hybrid is only used
        # to locate a lesion/prediction region; it does not affect any output.
        box=segmentation_crop(image_id,rgb,target,preds); x0,y0,x1,y1=box
        images=[rgb,np.dstack([two_d(target).numpy()*255]*3).astype(np.uint8),
                *[component_overlay(rgb,preds[name],target,True) for name in ("Coarse","Patch U-Net","Exhaustive","Uncertainty","V4b","Hybrid")]]
        for col,(title,image) in enumerate(zip(cols,images)):
            ax=fig.add_subplot(grid[row,col]); ax.imshow(image[y0:y1,x0:x1]); ax.axis("off")
            if row==0: ax.set_title(title,fontsize=8,pad=3)
            if col==0:
                inset_thumbnail(ax,rgb,box)
                # Keep the case identifier in the rendered panel: outer y-labels
                # are often cropped by journal layout workflows.
                ax.text(.02,.98,f"{dataset.upper()} {image_id}\n{case_label}",transform=ax.transAxes,
                        fontsize=6.3,color="white",ha="left",va="top",
                        bbox={"facecolor":"black","alpha":.72,"pad":1.6})
    fig.suptitle("Qualitative segmentation comparison (frozen cached reconstructions)",fontsize=13,y=.985)
    fig.legend(handles=[Patch(color=np.array(COLORS[x])/255,label=x.upper()) for x in ("tp","fp","fn")],loc="upper center",bbox_to_anchor=(.5,.945),ncol=3,frameon=False,fontsize=8)
    fig.text(.5,.91,"Threshold 0.5; fusion alpha=0.5. TP/FP/FN use one-to-one lesion matching; 7x7 display-only dilation improves visibility.",ha="center",fontsize=7)
    OUT.mkdir(parents=True,exist_ok=True); fig.savefig(OUT/"main_qualitative_segmentation_comparison.pdf"); fig.savefig(OUT/"main_qualitative_segmentation_comparison.png",dpi=300); plt.close(fig)

def selection_composite(v0,v4b):
    methods=("Uncertainty","V0","V4b","Hybrid")
    fig=plt.figure(figsize=(11.8,6.2)); grid=fig.add_gridspec(2,4,left=.025,right=.995,bottom=.055,top=.875,wspace=.035,hspace=.19)
    for row,(dataset,image_id) in enumerate(SELECTION_CASES):
        rec=record(cache(dataset),image_id); rgb=load_rgb(dataset,image_id); selected,_=values(rec,v0,v4b); fov=fov_mask(rgb); target=np.asarray(two_d(rec["target"])>0); h,w=fov.shape
        for col,name in enumerate(methods):
            patches=selected[name]
            if len(patches)!=5 or len(set(patches))!=5: raise ValueError(f"{image_id} {name}: expected five unique frozen selections")
            canvas=rgb.copy()
            # The native lesion mask is tiny at full-image scale. This dilation is
            # strictly display-only and makes GT locations legible beside patches.
            display_gt=cv2.dilate(target.astype(np.uint8),np.ones((7,7),np.uint8))>0
            canvas[display_gt]=(.35*canvas[display_gt]+.65*np.array(COLORS["fn"])).astype(np.uint8)
            zero=sum(float(fov[y:y+256,x:x+256].mean())==0 for x,y in patches)
            for x,y in patches:
                if not (0<=x and 0<=y and x+256<=w and y+256<=h): raise ValueError(f"{image_id} {name}: out-of-bounds frozen patch")
                cv2.rectangle(canvas,(x,y),(x+255,y+255),(255,220,0),2)
            ax=fig.add_subplot(grid[row,col]); ax.imshow(canvas); ax.axis("off")
            if row==0: ax.set_title(name if name=="Uncertainty" else name,fontsize=10,pad=4)
            if col==0:
                ax.text(.02,.98,f"DDR {image_id}",transform=ax.transAxes,fontsize=7,color="white",ha="left",va="top",
                        bbox={"facecolor":"black","alpha":.72,"pad":1.6})
            ax.text(.02,.02,f"K=5 | zero-FOV: {zero}",transform=ax.transAxes,fontsize=7,color="white",va="bottom",bbox={"facecolor":"black","alpha":.72,"pad":1.5})
    fig.suptitle("Spatial patch-selection comparison (actual frozen K=5 selections)",fontsize=13,y=.985)
    fig.legend(handles=[Patch(color=np.array(COLORS["fn"])/255,label="GT lesion"),Patch(color=(1,.86,0),label="selected 256x256 patch")],loc="upper center",bbox_to_anchor=(.5,.945),ncol=2,frameon=False,fontsize=7)
    fig.text(.5,.9,"Zero-FOV counts use the diagnostic native-RGB max(R,G,B)>13 mask; GT is 7x7 display-dilated. Background patches are retained, not relocated.",ha="center",fontsize=6.5)
    OUT.mkdir(parents=True,exist_ok=True); fig.savefig(OUT/"main_qualitative_patch_selection.pdf"); fig.savefig(OUT/"main_qualitative_patch_selection.png",dpi=300); plt.close(fig)

def main():
    v0,v4b=models(); segmentation_composite(v0,v4b); selection_composite(v0,v4b)
    print(f"Wrote frozen-cache qualitative composites to {OUT}")

if __name__=="__main__": main()
