import pandas as pd
import re, html, unicodedata, sys
from pathlib import Path
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import CountVectorizer
ROOT=Path(__file__).resolve().parents[1]
# Language-specific, deliberately conservative hand-curated function words.
STOP={'French':set('le la les un une des du de au aux ce cet cette ces et ou en dans sur pour par avec il elle ils elles nous vous je tu qui que quoi dont'.split()),'German':set('der die das den dem des ein eine einer einem einen eines und oder im in am an auf zu zum zur mit von für ich du er sie es wir ihr sie'.split())}
TOKEN=RegexpTokenizer(r"[^\W\d_]+",flags=re.UNICODE)
def normalize(s):
    s=unicodedata.normalize('NFC',html.unescape(str(s))).lower()
    s=re.sub(r'https?://\S+|www\.\S+',' ',s)
    s=re.sub(r'<[^>]+>',' ',s)
    s=re.sub(r'[^\w\s’\'-]',' ',s,flags=re.UNICODE)
    return ' '.join(TOKEN.tokenize(s))
def tokens(s,language):
    return ' '.join(w for w in normalize(s).split() if w not in STOP[language])
def main(path):
    d=pd.read_csv(path); x=d[d.Review_Language.isin(STOP)&d.source.eq(0)].copy()
    a=x.Upside_Review.fillna('').str.strip(); b=x.Downside_Review.fillna('').str.strip()
    raw=pd.DataFrame({'id':x['Unnamed: 0'],'text':[u if u==v else (u+' '+v).strip() for u,v in zip(a,b)],'language':x.Review_Language,'rating':x.Review_Score,'source':'MAiDE-up','date':''})
    raw['sentiment']=raw.rating.map(lambda r:'Negative' if r<5 else 'Neutral' if r<7 else 'Positive' if pd.notna(r) else None)
    raw.to_csv(ROOT/'data/raw/raw_data.csv',index=False)
    log=[]; c=raw.copy()
    def filter_rows(name,mask):
        nonlocal c
        before=len(c); c=c.loc[mask].copy(); log.append({'step':name,'before':before,'removed':before-len(c),'remaining':len(c)})
    filter_rows('Missing text',c.text.str.strip().ne(''))
    filter_rows('Invalid rating',c.rating.between(1,10))
    c['normalized_text']=c.text.map(normalize)
    filter_rows('Duplicate normalized text',~c.duplicated(['language','normalized_text']))
    filter_rows('Fewer than three words',c.normalized_text.str.split().str.len().ge(3))
    c['clean_text']=[tokens(t,l) for t,l in zip(c.text,c.language)]
    filter_rows('Empty after stopword removal',c.clean_text.ne(''))
    c.to_csv(ROOT/'data/cleaned/cleaned_data.csv',index=False)
    pd.DataFrame(log).to_csv(ROOT/'outputs/cleaning_log.csv',index=False)
    counts=pd.crosstab(c.language,c.sentiment); counts.to_csv(ROOT/'outputs/class_distribution.csv')
    print(pd.DataFrame(log).to_string(index=False)); print(counts); print('Raw:',len(raw),'Clean:',len(c)); print('Missing upside/downside:',a.eq('').sum(),b.eq('').sum())
if __name__=='__main__': main(sys.argv[1])
