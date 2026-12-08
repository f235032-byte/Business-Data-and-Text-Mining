"""Validation tuning and held-out test evaluation, seed 42."""
from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_sample_weight
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; LABELS=['Negative','Neutral','Positive']
def metrics(y,p):
    return dict(accuracy=accuracy_score(y,p),precision_macro=precision_score(y,p,average='macro',labels=LABELS,zero_division=0),recall_macro=recall_score(y,p,average='macro',labels=LABELS,zero_division=0),f1_macro=f1_score(y,p,average='macro',labels=LABELS,zero_division=0),f1_weighted=f1_score(y,p,average='weighted',zero_division=0),support=len(y))
def pipe(est):
    return Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b[^\W\d_]+\b')),('classifier',est)])
def main():
    train,val=[pd.read_csv(ROOT/f'data/cleaned/{s}.csv').fillna('') for s in ['train','validation']]
    x,y=train.feature_text,train.sentiment
    candidates={'naive_bayes':[(a,MultinomialNB(alpha=a)) for a in [.1,.5,1]],'logistic_regression':[(c,LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=42)) for c in [.5,2,10]],'linear_svm':[(c,LinearSVC(C=c,class_weight='balanced',random_state=42)) for c in [.25,1,4]],'random_forest':[(n,RandomForestClassifier(n_estimators=n,class_weight='balanced',random_state=42,n_jobs=2,max_features='sqrt')) for n in [100,200]]}
    winners={}; tuning=[]; out=ROOT/'outputs'; (out/'confusion_matrices').mkdir(exist_ok=True)
    for name, options in candidates.items():
        best=-1
        for param,est in options:
            model=CalibratedClassifierCV(pipe(est),cv=3) if name=='linear_svm' else pipe(est)
            kwargs={'classifier__sample_weight':compute_sample_weight('balanced',y)} if name=='naive_bayes' else {}
            model.fit(x,y,**kwargs); score=metrics(val.sentiment,model.predict(val.feature_text))
            tuning.append(dict(model=name,parameter=param,**score)); print(name,param,score['f1_macro'],flush=True)
            if score['f1_macro']>best: best=score['f1_macro']; winners[name]=(model,param,score)
    chosen=max(winners,key=lambda n:winners[n][2]['f1_macro']); print('Selected',chosen,flush=True)
    pd.DataFrame(tuning).to_csv(out/'validation_tuning.csv',index=False)
    test=pd.read_csv(ROOT/'data/cleaned/test.csv').fillna(''); rows=[]; langrows=[]; reports={}; matrices={}
    for name,(model,param,v) in winners.items():
        pred=model.predict(test.feature_text); rows.append(dict(model=name,parameter=param,validation_f1_macro=v['f1_macro'],**metrics(test.sentiment,pred))); joblib.dump(model,ROOT/f'models/{name}.joblib',compress=3)
        reports[name]={}; matrices[name]={}
        for lang in ['All','French','German']:
            mask=np.ones(len(test),dtype=bool) if lang=='All' else test.language.eq(lang).to_numpy(); yt=test.sentiment[mask]; yp=pred[mask]; cm=confusion_matrix(yt,yp,labels=LABELS); matrices[name][lang]=cm.tolist(); reports[name][lang]=classification_report(yt,yp,labels=LABELS,output_dict=True,zero_division=0)
            if lang!='All': langrows.append(dict(model=name,language=lang,**metrics(yt,yp)))
            fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(ax=ax,cmap='Blues',colorbar=False); ax.set_title(f'{name} | {lang}'); fig.tight_layout(); fig.savefig(out/f'confusion_matrices/{name}_{lang}.png',dpi=150); plt.close(fig)
    model=winners[chosen][0]; joblib.dump(model,ROOT/'models/best_model.joblib',compress=3); pred=model.predict(test.feature_text); errs=test.loc[pred!=test.sentiment,['id','language','text','rating','sentiment']].copy(); errs['predicted']=pred[pred!=test.sentiment]; errs['explanation']=errs.apply(lambda r:'Possible ambiguity of mid-range rating; inspect mixed wording.' if r.sentiment=='Neutral' else 'Possible class-boundary confusion or mixed wording; not a proven cause.',axis=1)
    errs.to_csv(out/'misclassified_examples.csv',index=False); df=pd.DataFrame(rows); df.to_csv(out/'model_results.csv',index=False); pd.DataFrame(langrows).to_csv(out/'language_wise_metrics.csv',index=False)
    for fn,data in [('model_results.json',dict(best_model=chosen,selection='validation macro F1',results=rows)),('classification_reports.json',reports),( 'confusion_matrices.json',matrices)]: (out/fn).write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(df.to_string(index=False)); print(pd.DataFrame(langrows).to_string(index=False)); print('errors',len(errs)); print(errs.head(5).to_string(index=False))
if __name__=='__main__': main()
