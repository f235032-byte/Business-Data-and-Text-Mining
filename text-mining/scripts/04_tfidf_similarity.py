"""Training-only TF-IDF; stratification by language and sentiment."""
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
EXTRA={'French':set('l d j m t s c à est sont était étaient être a ont avait avoir se sa son ses leur leurs notre nos votre vos y'.split()),'German':set('war waren ist sind bin bist sein hat haben hatte hatten wurde wurden sich uns euch mein meine dein deine unser unsere ihr ihre'.split())}
def refine(text,language):
    return ' '.join(w for w in text.split() if w not in EXTRA[language])
def main():
    d=pd.read_csv(ROOT/'data/cleaned/cleaned_data.csv'); d['feature_text']=[refine(t,l) for t,l in zip(d.clean_text,d.language)]
    strata=d.language+'_'+d.sentiment
    train,rest=train_test_split(d,test_size=.30,random_state=42,stratify=strata)
    val,test=train_test_split(rest,test_size=.5,random_state=42,stratify=rest.language+'_'+rest.sentiment)
    for name,part in [('train',train),('validation',val),('test',test)]:
        part.to_csv(ROOT/f'data/cleaned/{name}.csv',index=False)
    counts=pd.concat([p.assign(split=n) for n,p in [('train',train),('validation',val),('test',test)]]).groupby(['split','language','sentiment']).size().rename('count').reset_index(); counts.to_csv(ROOT/'outputs/split_counts.csv',index=False)
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r'(?u)\b[^\W\d_]+\b'); X=v.fit_transform(train.feature_text); joblib.dump(v,ROOT/'models/tfidf_vectorizer.joblib'); terms=v.get_feature_names_out()
    rows=[]
    for lang in ['French','German']:
        for label in ['All','Positive','Neutral','Negative']:
            mask=(train.language.eq(lang)&(train.sentiment.eq(label) if label!='All' else True)).to_numpy(); scores=np.asarray(X[mask].mean(axis=0)).ravel(); idx=np.argsort(-scores)[:15]
            rows.extend(dict(language=lang,sentiment=label,term=terms[i],mean_tfidf=scores[i]) for i in idx)
    t=pd.DataFrame(rows); t.to_csv(ROOT/'outputs/tfidf_terms.csv',index=False)
    for lang in ['French','German']:
        p=t[(t.language==lang)&(t.sentiment=='All')].head(10).iloc[::-1]; fig,ax=plt.subplots(figsize=(8,5)); ax.barh(p.term,p.mean_tfidf); ax.set(title=f'{lang}: training-only mean TF-IDF',xlabel='Mean TF-IDF'); fig.tight_layout(); fig.savefig(ROOT/f'outputs/charts/06_tfidf_{lang}.png',dpi=150); plt.close(fig)
    # Deterministic examples: first training review containing hotel-room word and its nearest same-language neighbour; cross-language nearest neighbour to French anchor.
    pairs=[]
    for lang,word in [('French','chambre'),('German','zimmer')]:
        inds=np.flatnonzero(train.language.eq(lang).to_numpy()); anchor=next(i for i in inds if word in train.iloc[i].feature_text.split()); sim=cosine_similarity(X[anchor],X[inds]).ravel(); sim[inds==anchor]=-1; j=inds[sim.argmax()]; pairs.append((lang,anchor,j));
        if lang=='French':
            other=np.flatnonzero(train.language.eq('German').to_numpy()); j2=other[cosine_similarity(X[anchor],X[other]).ravel().argmax()]; pairs.append(('Cross-language',anchor,j2))
    out=[]
    for kind,i,j in pairs:
        a,b=train.iloc[i],train.iloc[j]; out.append(dict(pair=kind,id_a=a.id,id_b=b.id,language_a=a.language,language_b=b.language,text_a=a.text,text_b=b.text,cosine=float(cosine_similarity(X[i],X[j])[0,0])))
    pd.DataFrame(out).to_csv(ROOT/'outputs/cosine_similarity.csv',index=False)
    print('Splits',len(train),len(val),len(test),'features',len(terms),'empty feature texts',d.feature_text.eq('').sum()); print(t[t.sentiment.eq('All')].groupby('language').head(5).to_string(index=False)); print(pd.DataFrame(out)[['pair','id_a','id_b','cosine','text_a','text_b']].to_string(index=False))
if __name__=='__main__': main()
