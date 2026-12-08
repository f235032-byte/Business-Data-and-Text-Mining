from .ui import *

def build(a):
    w,l=page()
    l.addWidget(heading('Text analytics'))
    l.addWidget(subtext('Explore word frequency, TF-IDF and document-length patterns for French and German hotel reviews.'))

    row=QHBoxLayout(); lang=combo(LANGUAGES); sent=combo(['All']+LABELS); row.addWidget(lang); row.addWidget(sent); l.addLayout(row)
    tabs=QTabWidget(); l.addWidget(tabs,1); figs=[]
    for name in ['Word frequency','Training TF-IDF','Document lengths']:
        f,c=chart(); tabs.addTab(c,name); figs.append((f,c))

    def refresh(*_):
        la,sa=lang.currentText(),sent.currentText()
        for idx,((f,c),series,title) in enumerate(zip(figs[:2],[a.frequencies(la,sa),a.terms(la,sa)],['Token counts','Mean training TF-IDF'])):
            f.clear(); ax=f.add_subplot()
            color=PALETTE['medium'] if idx==0 else PALETTE['accent']
            series.iloc[::-1].plot.barh(ax=ax,color=color,edgecolor=PALETTE['dark'])
            ax.set_xlabel(title)
            style_axes(ax, f'{title} — {la} ({sa})')
            c.draw_idle()

        f,c=figs[2]; f.clear(); d=a.filter(la,sa)
        ax,bx=f.subplots(1,2)
        ax.hist(d.text.str.split().str.len(),bins=25,color=PALETTE['medium'],edgecolor=PALETTE['dark'])
        style_axes(ax,'Words per review')
        bx.hist(d.text.str.len(),bins=25,color=PALETTE['soft'],edgecolor=PALETTE['dark'])
        style_axes(bx,'Characters per review')
        c.draw_idle()

    lang.currentTextChanged.connect(refresh); sent.currentTextChanged.connect(refresh); refresh()

    l.addWidget(heading('Cosine similarity'))
    l.addWidget(subtext('Compare lexical similarity between two French/German review texts.'))
    row=QHBoxLayout(); texts=[]; langs=[]
    for i in range(2):
        p,v=page(); cb=combo(LANGUAGES); txt=QPlainTextEdit(); txt.setPlaceholderText(f'Enter document {i+1}'); txt.setMaximumHeight(85); v.addWidget(cb); v.addWidget(txt); row.addWidget(p); texts.append(txt); langs.append(cb)
    l.addLayout(row)
    button=QPushButton('Calculate similarity'); out=QLabel('Lexical overlap only, not semantic translation.'); out.setObjectName('subtext')
    l.addWidget(button); l.addWidget(out)
    button.clicked.connect(lambda:action(lambda:out.setText(f'Cosine similarity: {a.similarity(texts[0].toPlainText(),langs[0].currentText(),texts[1].toPlainText(),langs[1].currentText()):.4f}'),w))
    return w
