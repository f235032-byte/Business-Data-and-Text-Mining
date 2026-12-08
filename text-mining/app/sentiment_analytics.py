from .ui import *

def build(a):
    w,l=page()
    l.addWidget(heading('Sentiment analytics'))
    l.addWidget(subtext('Review the sentiment mix by language and predict new French or German hotel-review sentiment with the selected trained model.'))

    row=QHBoxLayout(); counts=a.counts()
    for d,title in [(counts,'Review counts'),(counts.div(counts.sum(axis=1),axis=0)*100,'Within-language percentage')]:
        f,c=chart(); ax=f.add_subplot()
        d.plot.bar(ax=ax,rot=0,color=CHART_COLORS,edgecolor=PALETTE['dark'])
        ax.set_ylabel('Count' if 'counts' in title.lower() else 'Percentage')
        style_axes(ax,title)
        row.addWidget(c)
    l.addLayout(row,1)

    l.addWidget(heading('Predict sentiment'))
    lang=combo(['Auto']+LANGUAGES)
    txt=QPlainTextEdit(); txt.setPlaceholderText('Type a French or German hotel review'); txt.setMaximumHeight(115)
    l.addWidget(lang); l.addWidget(txt)
    b=QPushButton('Predict'); l.addWidget(b)
    out=QLabel('Model: '+NAMES[a.meta['best_model']]); out.setWordWrap(True); out.setObjectName('subtext'); l.addWidget(out)

    def run():
        language,label,p=a.predict(txt.toPlainText(),lang.currentText())
        out.setText(f'{language} | {label} | Estimated confidence: {p[label]:.1%}\n'+'  •  '.join(f'{k}: {v:.1%}' for k,v in p.items()))
    b.clicked.connect(lambda:action(run,w))
    return w
