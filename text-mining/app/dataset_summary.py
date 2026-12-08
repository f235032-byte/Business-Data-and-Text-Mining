from .ui import *

def build(a):
    w,l=page()
    l.addWidget(heading('Dataset overview'))
    l.addWidget(subtext(f'{len(a.data):,} cleaned reviews  |  {len(a.raw):,} raw reviews  |  {len(a.raw)-len(a.data)} removed  |  {int(a.raw.text.fillna("").str.strip().eq("").sum())} missing texts'))

    summary=table(); fill(summary,a.counts().reset_index()); summary.setMaximumHeight(130); l.addWidget(summary)
    log=table(); fill(log,a.log); log.setMaximumHeight(180); l.addWidget(log)

    controls=QHBoxLayout()
    lang=combo(['All']+LANGUAGES)
    sent=combo(['All']+LABELS)
    q=QLineEdit(); q.setPlaceholderText('Search original review text')
    count=QLabel(); count.setObjectName('subtext')
    for x in [lang,sent,q,count]: controls.addWidget(x)
    l.addLayout(controls)

    t=table(); l.addWidget(t,1)
    def refresh(*_):
        d=a.filter(lang.currentText(),sent.currentText(),q.text())
        fill(t,d)
        count.setText(f'{len(d)} reviews')
    lang.currentTextChanged.connect(refresh); sent.currentTextChanged.connect(refresh); q.textChanged.connect(refresh); refresh()
    return w
