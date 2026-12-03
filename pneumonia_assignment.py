"""Assignment 3: reproducible pneumonia classification, Grad-CAM and LIME.
Run: python pneumonia_assignment.py --stage all
Data: data/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg
"""
from pathlib import Path
import os,sys,json,time,random,hashlib,re,copy,argparse,platform
ROOT=Path(__file__).resolve().parent
# Optional existing local environment; requirements.txt supports independent installation.
for ancestor in ROOT.parents:
 local=ancestor/'Week6/Assignment/work/ml_packages'
 if local.exists():sys.path.insert(0,str(local));break
EXTRA=ROOT/'work/ml_extra'
if EXTRA.exists():sys.path.insert(0,str(EXTRA))
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import vgg16
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,confusion_matrix,roc_auc_score,r2_score
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
SEED=2026;SIZE=160;CLASSES=['NORMAL','PNEUMONIA'];THREADS=6
OUT=ROOT/'Results';FIG=OUT/'figures';MODELS=OUT/'models'
for folder in [OUT,FIG,MODELS]:folder.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(THREADS)
def seed_all(seed=SEED):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
seed_all()
def savejson(name,value):
 (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda o:o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
def patient_key(name):
 m=re.match(r'(person\d+)_',name)
 if m:return 'pneumonia_'+m.group(1)
 m=re.match(r'((?:NORMAL2-)?IM-\d+)-',name)
 return 'normal_'+m.group(1) if m else 'unparsed_'+name
def prepare():
 if (OUT/'manifest.csv').exists():return pd.read_csv(OUT/'manifest.csv')
 rows=[];bad=[];start=time.time()
 for src in ['train','val','test']:
  for label,cls in enumerate(CLASSES):
   for f in sorted((ROOT/'data'/src/cls).glob('*')):
    if f.suffix.lower() not in ['.jpeg','.jpg','.png']:continue
    try:
     with Image.open(f) as im:
      rgb=im.convert('RGB');a=np.asarray(rgb)
      sha=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
      rows.append(dict(path=f.relative_to(ROOT).as_posix(),image_id=f.name,label=label,source_split=src,patient_key=patient_key(f.stem),pixel_sha256=sha,width=im.width,height=im.height))
    except Exception as e:bad.append({'path':str(f),'reason':str(e)})
  print('Audited',src,len(rows),'images',round(time.time()-start),'seconds',flush=True)
 raw=pd.DataFrame(rows);raw.to_csv(OUT/'source_manifest.csv',index=False)
 test=raw[raw.source_split=='test'].drop_duplicates('pixel_sha256').copy()
 excluded=[]
 for _,r in raw[raw.source_split=='test'].loc[lambda d:d.duplicated('pixel_sha256')].iterrows():excluded.append({**r.to_dict(),'reason':'duplicate_within_test'})
 pool=raw[raw.source_split!='test'].copy();test_hash=set(test.pixel_sha256);test_ids=set(test.patient_key)
 keep=[];seen=set()
 for _,r in pool.iterrows():
  reason='decoded_pixel_overlap_with_test' if r.pixel_sha256 in test_hash else 'inferred_patient_overlap_with_test' if r.patient_key in test_ids else 'duplicate_within_development' if r.pixel_sha256 in seen else None
  if reason:excluded.append({**r.to_dict(),'reason':reason})
  else:keep.append(r.to_dict());seen.add(r.pixel_sha256)
 pool=pd.DataFrame(keep);pool['split']='train';rng=np.random.default_rng(SEED)
 for label in [0,1]:
  ids=np.array(sorted(pool.loc[pool.label==label,'patient_key'].unique()));rng.shuffle(ids)
  val=set(ids[:max(1,round(.2*len(ids)))]);pool.loc[pool.patient_key.isin(val),'split']='validation'
 test['split']='test';df=pd.concat([pool,test],ignore_index=True)
 for s1,s2 in [('train','validation'),('train','test'),('validation','test')]:
  a=df[df.split==s1];b=df[df.split==s2]
  assert not set(a.pixel_sha256)&set(b.pixel_sha256)
  assert not set(a.patient_key)&set(b.patient_key)
 df.to_csv(OUT/'manifest.csv',index=False);pd.DataFrame(excluded).to_csv(OUT/'excluded_images.csv',index=False)
 audit={'source_counts':raw.groupby(['source_split','label']).size().unstack(fill_value=0).to_dict('index'),'raw_images':len(raw),'unreadable':bad,'exclusion_reasons':pd.Series([r['reason'] for r in excluded]).value_counts().to_dict(),'final_counts':df.groupby(['split','label']).size().unstack(fill_value=0).to_dict('index'),'final_unique_images':len(df),'seed':SEED,'patient_key_rule':'personN across pneumonia suffixes; IM-N or NORMAL2-IM-N for normal images; inferred from filenames, not verified clinical IDs','unparsed_patient_keys':int(df.patient_key.str.startswith('unparsed_').sum()),'original_size_range':{'width':[int(raw.width.min()),int(raw.width.max())],'height':[int(raw.height.min()),int(raw.height.max())]}}
 savejson('data_audit.json',audit);print(json.dumps(audit),flush=True);return df
def tensors(df,size=SIZE):
 arrays=[]
 for p in df.path:
  with Image.open(ROOT/p) as im:arrays.append(np.asarray(im.convert('L').resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255)
 return torch.from_numpy(np.array(arrays)[:,None]),torch.tensor(df.label.to_numpy(),dtype=torch.long)
class SmallCNN(nn.Module):
 def __init__(self):
  super().__init__();layers=[];c=1
  for n in [16,32,64,96]:
   layers.extend([nn.Conv2d(c,n,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)]);c=n
  self.features=nn.Sequential(*layers);self.pool=nn.AdaptiveAvgPool2d((2,2));self.head=nn.Sequential(nn.Flatten(),nn.Linear(384,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,2))
 def forward(self,x):return self.head(self.pool(self.features(x)))
 @property
 def target_layer(self):return self.features[9]
class VGGTransfer(nn.Module):
 def __init__(self,load_pretrained=False):
  super().__init__();net=vgg16(weights=None)
  if load_pretrained:
   weights=ROOT/'work/vgg16-397923af.pth'
   if not weights.exists():
    state=torch.hub.load_state_dict_from_url('https://download.pytorch.org/models/vgg16-397923af.pth',model_dir=str(ROOT/'work'),check_hash=True)
   else:state=torch.load(weights,map_location='cpu',weights_only=True)
   net.load_state_dict(state)
  self.features=net.features;self.pool=nn.AdaptiveAvgPool2d((2,2))
  self.head=nn.Sequential(nn.Flatten(),nn.Linear(2048,128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,2))
  for p in self.features.parameters():p.requires_grad_(False)
  self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
 def representation(self,x):return self.pool(self.features((x.repeat(1,3,1,1)-self.mean)/self.std))
 def forward(self,x):return self.head(self.representation(x))
 @property
 def target_layer(self):return self.features[29]
def probs(model,x,batch=32):
 model.eval();out=[]
 with torch.no_grad():
  for chunk in x.split(batch):out.append(model(chunk).softmax(1).numpy())
 return np.concatenate(out)
def metrics(y,p):
 y=np.asarray(y);pred=(p[:,1]>=.5).astype(int);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred),'macro_f1':f1_score(y,pred,average='macro'),'accuracy':accuracy_score(y,pred),'auc':roc_auc_score(y,p[:,1]),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'n':len(y)}
def fit_neural(model,x,y,vx,vy,name,epochs=20,lr=.001):
 seed_all();class_weight=len(y)/(2*torch.bincount(y).float());loss_fn=nn.CrossEntropyLoss(weight=class_weight)
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
 history=[];best=-1;beststate=None;wait=0;start=time.time()
 for epoch in range(1,epochs+1):
  model.train();loss_sum=0;order=torch.randperm(len(y))
  for ids in order.split(64):
   xb=x[ids];opt.zero_grad();loss=loss_fn(model(xb),y[ids]);loss.backward();opt.step();loss_sum+=loss.item()*len(ids)
  vp=probs(model,vx);val=metrics(vy,vp);row={'epoch':epoch,'train_loss':loss_sum/len(y),'val_f1':val['f1'],'val_loss':float(loss_fn(torch.log(torch.tensor(vp).clamp_min(1e-8)),vy))};history.append(row)
  print(name,'epoch',epoch,'loss',round(row['train_loss'],4),'val F1',round(val['f1'],4),'elapsed',round(time.time()-start),flush=True)
  if val['f1']>best+1e-8:best=val['f1'];beststate=copy.deepcopy(model.state_dict());bestepoch=epoch;wait=0
  else:wait+=1
  if wait>=5:break
 model.load_state_dict(beststate);pd.DataFrame(history).to_csv(OUT/(name+'_history.csv'),index=False)
 return {'best_epoch':bestepoch,'epochs_run':epoch,'training_seconds':time.time()-start,'class_weights':class_weight.tolist(),'history':history}
def train():
 df=prepare();splits={s:df[df.split==s].reset_index(drop=True) for s in ['train','validation','test']}
 data={s:tensors(d) for s,d in splits.items()};tx,ty=data['train'];vx,vy=data['validation'];ex,ey=data['test'];results={}
 # Baseline on low-resolution grayscale pixels. Learned scaling uses training only.
 bx={s:F.interpolate(x,size=(32,32),mode='bilinear',align_corners=False).flatten(1).numpy() for s,(x,y) in data.items()}
 if not (MODELS/'pixel_logistic.joblib').exists():
  start=time.time();base=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=1500,random_state=SEED));base.fit(bx['train'],ty.numpy());joblib.dump(base,MODELS/'pixel_logistic.joblib');savejson('pixel_logistic_training.json',{'training_seconds':time.time()-start})
 else:base=joblib.load(MODELS/'pixel_logistic.joblib')
 results['Pixel logistic']={'validation':metrics(vy,base.predict_proba(bx['validation'])),'test':metrics(ey,base.predict_proba(bx['test']))}
 predictions={'Pixel logistic':base.predict_proba(bx['test'])}
 cnn=SmallCNN()
 if not (MODELS/'small_cnn.pt').exists():
  rec=fit_neural(cnn,tx,ty,vx,vy,'small_cnn',epochs=20);torch.save(cnn.state_dict(),MODELS/'small_cnn.pt');savejson('small_cnn_training.json',rec)
 else:cnn.load_state_dict(torch.load(MODELS/'small_cnn.pt',weights_only=True))
 results['Small CNN']={'validation':metrics(vy,probs(cnn,vx)),'test':metrics(ey,probs(cnn,ex))};predictions['Small CNN']=probs(cnn,ex)
 del cnn
 vgg=VGGTransfer(load_pretrained=not (MODELS/'vgg16_transfer.pt').exists())
 if not (MODELS/'vgg16_transfer.pt').exists():
  feats={};start=time.time();vgg.eval()
  for s,(x,y) in data.items():
   cache=ROOT/'work'/('vgg_features_'+s+'.pt')
   if cache.exists():feats[s]=torch.load(cache,weights_only=True)
   else:
    chunks=[]
    with torch.no_grad():
     for i,chunk in enumerate(x.split(32)):
      chunks.append(vgg.representation(chunk))
      if i%20==0:print('VGG features',s,min((i+1)*32,len(x)),'/',len(x),'elapsed',round(time.time()-start),flush=True)
    feats[s]=torch.cat(chunks);torch.save(feats[s],cache)
  rec=fit_neural(vgg.head,feats['train'],ty,feats['validation'],vy,'vgg16_transfer',epochs=40);rec['feature_extraction_seconds']=time.time()-start-rec['training_seconds'];torch.save(vgg.state_dict(),MODELS/'vgg16_transfer.pt');savejson('vgg16_transfer_training.json',rec)
  vp=probs(vgg.head,feats['validation']);ep=probs(vgg.head,feats['test'])
 else:
  vgg.load_state_dict(torch.load(MODELS/'vgg16_transfer.pt',weights_only=True));vp=probs(vgg,vx);ep=probs(vgg,ex)
 results['VGG16 transfer']={'validation':metrics(vy,vp),'test':metrics(ey,ep)};predictions['VGG16 transfer']=ep
 chosen=max(['Small CNN','VGG16 transfer'],key=lambda name:results[name]['validation']['f1'])
 savejson('model_results.json',{'models':results,'selected_for_xai':chosen,'selection_rule':'Highest validation binary F1 among differentiable CNN models at fixed threshold 0.5; test performance not used for selection','threshold':.5,'positive_label':1})
 for name,pr in predictions.items():
  pred=splits['test'].copy();pred['p_pneumonia']=pr[:,1];pred['predicted']=(pr[:,1]>=.5).astype(int);pred.to_csv(OUT/(name.lower().replace(' ','_')+'_predictions.csv'),index=False)
  cm=confusion_matrix(ey,pred.predicted,labels=[0,1]);fig,ax=plt.subplots(figsize=(4.6,4));ax.imshow(cm,cmap='Blues')
  for i in range(2):
   for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>cm.max()/2 else 'black')
  ax.set(xticks=[0,1],yticks=[0,1],xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted class',ylabel='Reference class',title=name);fig.tight_layout();fig.savefig(FIG/(name.lower().replace(' ','_')+'_confusion.png'),dpi=170);plt.close(fig)
 summary=pd.DataFrame([{**{'model':n},**r['test'],'validation_f1':r['validation']['f1']} for n,r in results.items()]);summary.to_csv(OUT/'model_comparison.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for n in ['small_cnn','vgg16_transfer']:
  h=pd.read_csv(OUT/(n+'_history.csv'));axes[0].plot(h.epoch,h.train_loss,label=n);axes[1].plot(h.epoch,h.val_f1,label=n)
 axes[0].set(xlabel='Epoch',ylabel='Weighted training cross entropy');axes[1].set(xlabel='Epoch',ylabel='Validation binary F1',ylim=(0,1));axes[0].legend();axes[1].legend();fig.tight_layout();fig.savefig(FIG/'learning_curves.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4));xx=np.arange(3);ax.bar(xx-.18,summary.validation_f1,.36,label='Validation');ax.bar(xx+.18,summary.f1,.36,label='Test');ax.set(xticks=xx,xticklabels=summary.model,ylim=(0,1.05),ylabel='Binary F1 (PNEUMONIA positive)');ax.legend();fig.tight_layout();fig.savefig(FIG/'f1_comparison.png',dpi=170);plt.close(fig)
 savejson('environment.json',{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':__import__('sklearn').__version__,'torchvision':__import__('torchvision').__version__,'device':'CPU','threads':THREADS,'seed':SEED,'input_size':SIZE,'date':'2026-11-24'})
 print(summary.to_string(index=False),flush=True);print('XAI model selected using validation:',chosen,flush=True)
def gradcam(model,x,target):
 activations=[]
 def hook(module,inp,out):activations.append(out)
 handle=model.target_layer.register_forward_hook(hook)
 try:
  model.eval();scores=model(x.clone().requires_grad_(True));a=activations[0];grad=torch.autograd.grad(scores[0,target],a)[0];weights=grad.mean((2,3),keepdim=True);raw=F.relu((weights*a).sum(1,keepdim=True));cam=F.interpolate(raw,size=(SIZE,SIZE),mode='bilinear',align_corners=False)[0,0].detach().numpy()
  return cam,tuple(a.shape)
 finally:handle.remove()
def lime_grid(model,x,target,seed=SEED,samples=512):
 """LIME: binary region masks, cosine kernel, weighted ridge local surrogate.
 All 64 regular-grid regions are retained; signed coefficients are displayed.
 """
 rng=np.random.default_rng(seed);z=rng.integers(0,2,size=(samples,64)).astype(np.float32);z[0]=1
 dist=1-np.sqrt(z.mean(1));weights=np.sqrt(np.exp(-(dist**2)/(.25**2)))
 baseline=float(x.mean());scores=[];start=time.time()
 for chunk in torch.from_numpy(z).split(32):
  masks=F.interpolate(chunk.reshape(-1,1,8,8),size=(SIZE,SIZE),mode='nearest');masked=x*masks+baseline*(1-masks);scores.extend(probs(model,masked)[:,target])
 scores=np.asarray(scores);reg=Ridge(alpha=1.0,fit_intercept=True);reg.fit(z,scores,sample_weight=weights)
 from lime.lime_base import LimeBase
 official=LimeBase(lambda d:np.sqrt(np.exp(-(d**2)/(.25**2))),random_state=seed)
 intercept,explanation,fit,local=official.explain_instance_with_data(z,np.stack([1-scores,scores],axis=1),dist,1,64,feature_selection='none',model_regressor=Ridge(alpha=1.0))
 official_coef=np.zeros(64)
 for index,value in explanation:official_coef[index]=value
 error=float(abs(official_coef-reg.coef_).max());assert error<1e-7,'LIME coefficient validation failed'
 coef=reg.coef_.reshape(8,8);map_=F.interpolate(torch.tensor(coef)[None,None],size=(SIZE,SIZE),mode='nearest')[0,0].numpy()
 return map_,{'weighted_r2':r2_score(scores,reg.predict(z),sample_weight=weights),'original_target_probability':float(scores[0]),'surrogate_original_probability':float(reg.predict(np.ones((1,64)))[0]),'intercept':float(reg.intercept_),'baseline_gray':baseline,'seconds':time.time()-start,'seed':seed,'samples':samples,'official_lime_coefficient_max_error':error},coef
def normalized(a):return (a-a.min())/(a.max()-a.min()+1e-12)
def cell_scores(a):return np.asarray(a).reshape(8,20,8,20).mean((1,3)).ravel()
def occlusion(model,x,target,importance,seed=SEED):
 rng=np.random.default_rng(seed);k=13;idx=np.argsort(cell_scores(importance))[-k:];mask=np.ones(64,dtype=np.float32);mask[idx]=0;masks=[mask]
 for _ in range(10):
  m=np.ones(64,dtype=np.float32);m[rng.choice(64,k,replace=False)]=0;masks.append(m)
 m=F.interpolate(torch.tensor(np.array(masks)).reshape(-1,1,8,8),size=(SIZE,SIZE),mode='nearest');original=probs(model,x)[0,target];pert=probs(model,x*m+float(x.mean())*(1-m))[:,target]
 return {'target_drop':float(original-pert[0]),'random_drop_mean':float(np.mean(original-pert[1:])), 'random_drop_std':float(np.std(original-pert[1:]))}
def explain():
 df=prepare();res=json.loads((OUT/'model_results.json').read_text());chosen=res['selected_for_xai'];model=VGGTransfer() if chosen=='VGG16 transfer' else SmallCNN();checkpoint='vgg16_transfer.pt' if chosen=='VGG16 transfer' else 'small_cnn.pt';model.load_state_dict(torch.load(MODELS/checkpoint,weights_only=True));model.eval()
 pred=pd.read_csv(OUT/(chosen.lower().replace(' ','_')+'_predictions.csv'));pred=pred.sort_values('image_id');cases=[]
 for outcome,y,p in [('TN',0,0),('TP',1,1),('FP',0,1),('FN',1,0)]:
  eligible=pred[(pred.label==y)&(pred.predicted==p)]
  if len(eligible):r=eligible.iloc[0].to_dict();r['outcome']=outcome;r['case_id']='C'+str(len(cases)+1);cases.append(r)
 pd.DataFrame(cases).to_csv(OUT/'xai_cases.csv',index=False)
 case_results=[];panel=[]
 for case in cases:
  x,_=tensors(pd.DataFrame([case]));target=int(case['predicted']);start=time.time();cam,shape=gradcam(model,x,target);cam_time=time.time()-start
  lm,info,coef=lime_grid(model,x,target);lm2,info2,coef2=lime_grid(model,x,target,seed=SEED+1)
  row={**case,'explained_class':target,'activation_shape':shape,'gradcam_seconds':cam_time,'lime':info,'repeat_lime':info2,'lime_repeat_spearman':float(spearmanr(coef.ravel(),coef2.ravel()).statistic),'map_spearman':float(spearmanr(cell_scores(cam),coef.ravel()).statistic),'gradcam_occlusion':occlusion(model,x,target,cam),'lime_occlusion':occlusion(model,x,target,lm),'gradcam_all_zero':bool(cam.max()<=0)}
  np.savez(OUT/(case['case_id']+'_maps.npz'),gradcam=cam,lime=lm,lime_coefficients=coef,lime_repeat_coefficients=coef2)
  panel.append((case,x[0,0].numpy(),cam,lm));case_results.append(row);print('Explained',case['case_id'],case['outcome'],'LIME R2',round(info['weighted_r2'],3),'repeat rho',round(row['lime_repeat_spearman'],3),flush=True)
 for method,col in [('gradcam',2),('lime',3)]:
  fig,axes=plt.subplots(len(panel),2,figsize=(8,3.5*len(panel)),squeeze=False)
  for i,(case,img,cam,lm) in enumerate(panel):
   axes[i,0].imshow(img,cmap='gray',vmin=0,vmax=1);axes[i,0].set_title(f"{case['case_id']} {case['outcome']} | True: {CLASSES[int(case['label'])]}\n{case['image_id']}",fontsize=10)
   axes[i,1].imshow(img,cmap='gray',vmin=0,vmax=1)
   if method=='gradcam':artist=axes[i,1].imshow(normalized(cam),cmap='jet',vmin=0,vmax=1,alpha=.45);legend='Relative positive activation'
   else:
    lim=max(float(abs(lm).max()),1e-8);artist=axes[i,1].imshow(lm/lim,cmap='coolwarm',vmin=-1,vmax=1,alpha=.55);legend='Signed LIME coefficient / max |coefficient|'
   axes[i,1].set_title(f"Target: {CLASSES[int(case['predicted'])]} | P(PNEUMONIA)={case['p_pneumonia']:.3f}",fontsize=10)
   for ax in axes[i]:ax.axis('off')
  fig.colorbar(artist,ax=axes.ravel().tolist(),fraction=.025,pad=.025,label=legend);fig.savefig(FIG/(method+'_cases.png'),dpi=180,bbox_inches='tight');plt.close(fig)
  for case,img,cam,lm in panel:
   fig,axes=plt.subplots(1,3,figsize=(10,3.4));axes[0].imshow(img,cmap='gray');axes[1].imshow(img,cmap='gray');axes[1].imshow(normalized(cam),cmap='jet',alpha=.45,vmin=0,vmax=1);axes[2].imshow(img,cmap='gray');axes[2].imshow(lm/(abs(lm).max()+1e-12),cmap='coolwarm',alpha=.55,vmin=-1,vmax=1)
   for ax,t in zip(axes,['Original','Grad-CAM (positive evidence)','LIME (red + / blue −)']):ax.set_title(t,fontsize=11);ax.axis('off')
   fig.suptitle(f"{case['case_id']} {case['outcome']} | {case['image_id']} | P(PNEUMONIA)={case['p_pneumonia']:.3f}",fontsize=11);fig.tight_layout();fig.savefig(FIG/(case['case_id']+'_comparison.png'),dpi=170);plt.close(fig)
 # Predefined class-balanced audit, sampled without conditioning on prediction correctness.
 audit=pred.groupby('label',group_keys=False).sample(n=12,random_state=SEED);audit_rows=[]
 for _,case in audit.iterrows():
  x,_=tensors(pd.DataFrame([case]));target=int(case.predicted);cam,shape=gradcam(model,x,target);r=occlusion(model,x,target,cam);border=np.ones_like(cam,dtype=bool);border[16:-16,16:-16]=False
  r.update({'image_id':case.image_id,'label':int(case.label),'predicted':target,'p_pneumonia':float(case.p_pneumonia),'all_zero':bool(cam.max()<=0),'outer_border_mass':float(cam[border].sum()/cam.sum()) if cam.sum()>0 else None});audit_rows.append(r)
 pd.DataFrame(audit_rows).to_csv(OUT/'gradcam_audit.csv',index=False)
 # Independent implementation check against Captum for the first case.
 validation={}
 try:
  from captum.attr import LayerGradCam
  x,_=tensors(pd.DataFrame([cases[0]]));target=int(cases[0]['predicted']);ours,_=gradcam(model,x,target)
  other=LayerGradCam(model,model.target_layer).attribute(x,target=target,relu_attributions=True);other=F.interpolate(other,size=(SIZE,SIZE),mode='bilinear',align_corners=False)[0,0].detach().numpy();validation={'captum_max_absolute_difference':float(abs(ours-other).max()),'passed':bool(np.allclose(ours,other,atol=1e-6,rtol=1e-4))};assert validation['passed']
 except ImportError:validation={'captum':'not available'}
 savejson('xai_results.json',{'selected_model':chosen,'checkpoint':checkpoint,'cases':case_results,'gradcam_validation':validation,'audit':{'n':len(audit_rows),'mean_top_drop':np.mean([r['target_drop'] for r in audit_rows]),'mean_random_drop':np.mean([r['random_drop_mean'] for r in audit_rows]),'all_zero_count':sum(r['all_zero'] for r in audit_rows)},'case_rule':'First alphabetical image within TN, TP, FP and FN if available','lime_settings':{'grid':[8,8],'perturbations':512,'kernel':'sqrt(exp(-cosine_distance^2/0.25^2))','ridge_alpha':1,'baseline':'per-image grayscale mean','seeds':[2026,2027]},'occlusion_settings':{'grid':[8,8],'removed_cells':13,'fraction':13/64,'random_repeats':10,'baseline':'per-image grayscale mean','score':'predicted-class probability'}})
 fig,axes=plt.subplots(1,2,figsize=(7,3.6))
 for label,ax in enumerate(axes):
  row=df[df.label==label].sort_values('image_id').iloc[0];x,_=tensors(pd.DataFrame([row]));ax.imshow(x[0,0],cmap='gray');ax.set_title(CLASSES[label]+'\n'+row.image_id,fontsize=10);ax.axis('off')
 fig.tight_layout();fig.savefig(FIG/'class_examples.png',dpi=170);plt.close(fig)
 print('XAI complete',flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','prepare','train','explain'],default='all');args=parser.parse_args()
 if args.stage in ['all','prepare']:prepare()
 if args.stage in ['all','train']:train()
 if args.stage in ['all','explain']:explain()
