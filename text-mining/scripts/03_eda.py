"""Exploratory analysis of the cleaned dataset; no model fitting."""
from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'; CH=OUT/'charts'; CH.mkdir(parents=True,exist_ok=True)
LANG=['French','German']; CL=['Negative','Neutral','Positive']; COLORS=['#dc6666','#d8a344','#329984']
def save(fig,name):
    fig.tight_layout(); fig.savefig(CH/f'{name}.png',dpi=160,bbox_inches='tight'); plt.close(fig)
def main():
    d=pd.read_csv(ROOT/'data/cleaned/cleaned_data.csv'); d['words']=d.normalized_text.str.split().str.len(); d['characters']=d.text.str.len()
    counts=pd.crosstab(d.language,d.sentiment).reindex(index=LANG,columns=CL); pct=counts.div(counts.sum(axis=1),axis=0)*100
    counts.to_csv(OUT/'eda_counts.csv'); pct.to_csv(OUT/'eda_percentages.csv')
    summary=d.groupby('language')[['words','characters']].agg(['count','mean','median','std','min','max']); summary.to_csv(OUT/'eda_lengths.csv')
    ax=counts.sum(axis=1).plot.bar(color=['#3676af','#71a9d1'],rot=0,title='Cleaned reviews by language'); ax.set_ylabel('Reviews'); save(ax.figure,'01_language_counts')
    ax=counts.plot.bar(color=COLORS,rot=0,title='Sentiment counts by language'); ax.set_ylabel('Reviews'); save(ax.figure,'02_sentiment_counts')
    ax=pct.plot.bar(stacked=True,color=COLORS,rot=0,title='Sentiment composition by language'); ax.set_ylabel('Percent of reviews'); ax.set_ylim(0,100); save(ax.figure,'03_sentiment_percentages')
    for col in ['words','characters']:
        fig,ax=plt.subplots(figsize=(8,4)); bins=30
        for lang in LANG: ax.hist(d.loc[d.language.eq(lang),col],bins=bins,alpha=.48,label=lang)
        ax.set(xlabel=col.title(),ylabel='Reviews',title=f'Review length in {col}'); ax.legend(); save(fig,f'04_length_{col}')
    rows=[]
    for lang in LANG:
        for sentiment in ['All']+CL:
            sub=d[d.language.eq(lang)]; sub=sub if sentiment=='All' else sub[sub.sentiment.eq(sentiment)]
            freq=Counter(' '.join(sub.clean_text).split()).most_common(20)
            rows.extend({'language':lang,'sentiment':sentiment,'term':w,'count':n,'rank':i} for i,(w,n) in enumerate(freq,1))
            fig,ax=plt.subplots(figsize=(8,5)); terms,nums=zip(*freq[:12][::-1]); ax.barh(terms,nums,color='#3676af' if lang=='French' else '#329984'); ax.set(xlabel='Token occurrences',title=f'{lang}: {sentiment} reviews — frequent terms'); save(fig,f'05_frequency_{lang}_{sentiment}')
    pd.DataFrame(rows).to_csv(OUT/'word_frequencies.csv',index=False)
    print(counts); print(pct.round(2)); print(summary.round(2)); print(pd.DataFrame(rows).query("sentiment == 'All' and rank <= 5").to_string(index=False))
if __name__=='__main__': main()
