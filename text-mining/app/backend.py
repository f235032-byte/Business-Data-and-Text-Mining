"""Offline data and inference layer; no Qt dependency."""
from pathlib import Path
import importlib.util
import json
from collections import Counter
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ['French','German']
LABELS = ['Negative','Neutral','Positive']
def load_script(name):
    spec=importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
clean=load_script('02_clean'); feature=load_script('04_tfidf_similarity')
def prepare(text, language):
    if language not in LANGUAGES: raise ValueError('Select French or German.')
    return feature.refine(clean.tokens(text,language),language)
class Analytics:
    def __init__(self):
        self.data=pd.read_csv(ROOT/'data/cleaned/cleaned_data.csv').fillna('')
        self.raw=pd.read_csv(ROOT/'data/raw/raw_data.csv')
        self.log=pd.read_csv(ROOT/'outputs/cleaning_log.csv')
        self.results=pd.read_csv(ROOT/'outputs/model_results.csv')
        self.language_metrics=pd.read_csv(ROOT/'outputs/language_wise_metrics.csv')
        self.meta=json.loads((ROOT/'outputs/model_results.json').read_text())
        self.matrices=json.loads((ROOT/'outputs/confusion_matrices.json').read_text())
        self.reports=json.loads((ROOT/'outputs/classification_reports.json').read_text())
        self.model=joblib.load(ROOT/'models/best_model.joblib')
        self.vectorizer=joblib.load(ROOT/'models/tfidf_vectorizer.joblib')
        self.train=pd.read_csv(ROOT/'data/cleaned/train.csv').fillna('')
        self.X=self.vectorizer.transform(self.train.feature_text)
    def counts(self):
        return pd.crosstab(self.data.language,self.data.sentiment).reindex(index=LANGUAGES,columns=LABELS,fill_value=0)
    def filter(self,language='All',sentiment='All',query=''):
        d=self.data
        if language!='All': d=d[d.language==language]
        if sentiment!='All': d=d[d.sentiment==sentiment]
        if query: d=d[d.text.str.contains(query,case=False,regex=False)]
        return d[['id','language','rating','sentiment','text']]
    def frequencies(self,language,sentiment='All'):
        d=self.data[self.data.language==language]
        if sentiment!='All': d=d[d.sentiment==sentiment]
        return pd.Series(dict(Counter(w for t in d.clean_text for w in feature.refine(t,language).split()).most_common(12)),dtype=float)
    def terms(self,language,sentiment='All'):
        mask=self.train.language.eq(language)
        if sentiment!='All': mask &= self.train.sentiment.eq(sentiment)
        scores=np.asarray(self.X[mask.to_numpy()].mean(axis=0)).ravel(); ids=np.argsort(-scores)[:12]
        return pd.Series(scores[ids],index=self.vectorizer.get_feature_names_out()[ids])
    def detect(self,text):
        words=clean.normalize(text).split(); markers={'French':clean.STOP['French']|{'pas','très','chambre','hôtel','mais','bien'},'German':clean.STOP['German']|{'nicht','sehr','zimmer','hotel','aber','gut','kein'}}
        scores={l:sum(w in markers[l] for w in words) for l in LANGUAGES}
        if scores['French']==scores['German']: raise ValueError('Language ambiguous: select French or German manually.')
        return max(scores,key=scores.get)
    def predict(self,text,language):
        if not text.strip(): raise ValueError('Enter a review first.')
        language=self.detect(text) if language=='Auto' else language
        value=prepare(text,language)
        if not value or self.vectorizer.transform([value]).nnz==0: raise ValueError('No known vocabulary. Enter a longer French or German review.')
        probs=self.model.predict_proba([value])[0]; label=self.model.predict([value])[0]
        return language,label,{str(c):float(p) for c,p in zip(self.model.classes_,probs)}
    def similarity(self,a,la,b,lb):
        X=self.vectorizer.transform([prepare(a,la),prepare(b,lb)])
        if not X[0].nnz or not X[1].nnz: raise ValueError('Both texts must contain known vocabulary.')
        return float(cosine_similarity(X[0],X[1])[0,0])
    def interpretation(self):
        selected=self.results.set_index('model').loc[self.meta['best_model']]; top=self.results.loc[self.results.f1_macro.idxmax()]; cm=np.array(self.matrices[self.meta['best_model']]['All']); counts=self.counts(); neutral=cm[1,1]/cm[1].sum()
        return (f'Current sample: {len(self.data):,} genuine reviews; {len(self.raw)-len(self.data)} removed during cleaning. '
                f'French: {counts.loc["French"].sum()}; German: {counts.loc["German"].sum()}. Positive reviews: {counts.Positive.sum()}.\n\n'
                f'Validation-selected model: {self.meta["best_model"]}; validation macro F1 {selected.validation_f1_macro:.2%}; held-out test accuracy {selected.accuracy:.2%}; test macro F1 {selected.f1_macro:.2%}. '
                f'Highest test macro F1: {top.model} ({top.f1_macro:.2%}). Selection remains frozen.\n\n'
                f'Neutral recall: {neutral:.2%}. Mixed wording and rating-derived labels may contribute to confusion. '
                'Confidence is a calibrated estimate, not a guarantee. Lexical cosine similarity does not measure multilingual semantic equivalence. '
                'This sampled corpus is not representative of all hotel customers. The 6,000-review target remains unmet; language detection is heuristic, and near-duplicate audit remains pending.')
