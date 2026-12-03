from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import pneumonia_assignment as A
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
r=json.loads((A.OUT/'xai_results.json').read_text())
for method in ['gradcam','lime']:
 for part in [0,1]:
  fig,axes=plt.subplots(2,2,figsize=(9.2,8.3))
  for row,c in enumerate(r['cases'][part*2:part*2+2]):
   x,_=A.tensors(pd.DataFrame([c]));im=x[0,0].numpy();data=np.load(A.OUT/(c['case_id']+'_maps.npz'));m=data[method]
   axes[row,0].imshow(im,cmap='gray',vmin=0,vmax=1)
   axes[row,0].set_title(c['case_id']+' '+c['outcome']+' | reference: '+A.CLASSES[c['label']]+'\n'+c['image_id'],fontsize=10)
   axes[row,1].imshow(im,cmap='gray',vmin=0,vmax=1)
   if method=='gradcam':artist=axes[row,1].imshow(A.normalized(m),cmap='jet',vmin=0,vmax=1,alpha=.45)
   else:artist=axes[row,1].imshow(m/(abs(m).max()+1e-12),cmap='coolwarm',vmin=-1,vmax=1,alpha=.55)
   axes[row,1].set_title('Predicted / explained: '+A.CLASSES[c['predicted']]+'\nP(PNEUMONIA) = '+f"{c['p_pneumonia']:.4f}",fontsize=10)
   for ax in axes[row]:ax.axis('off')
  fig.subplots_adjust(left=.03,right=.97,bottom=.08,top=.94,wspace=.08,hspace=.28)
  cbax=fig.add_axes([.24,.035,.52,.015]);cb=fig.colorbar(artist,cax=cbax,orientation='horizontal')
  cb.set_label('Relative positive activation (within image)' if method=='gradcam' else 'Signed coefficient / maximum absolute coefficient (within image)',fontsize=9)
  cb.ax.tick_params(labelsize=8)
  fig.savefig(A.FIG/(method+f'_pair{part+1}.png'),dpi=180,bbox_inches='tight',pad_inches=.12);plt.close(fig)
 fig,ax=plt.subplots(figsize=(6,.55));fig.subplots_adjust(bottom=.55,top=.95,left=.02,right=.98)
 artist=ScalarMappable(norm=Normalize(0,1) if method=='gradcam' else Normalize(-1,1),cmap='jet' if method=='gradcam' else 'coolwarm')
 fig.colorbar(artist,cax=ax,orientation='horizontal');ax.tick_params(labelsize=9)
 fig.savefig(A.FIG/(method+'_legend.png'),dpi=160,bbox_inches='tight');plt.close(fig)
print('Report figures ready')
