from .ui import *

def build(a):
    w,l=page()
    l.addWidget(heading('What the results mean'))
    l.addWidget(subtext('Interpretation is based on measured values from the saved dataset and trained models.'))
    text=QPlainTextEdit(a.interpretation()); text.setReadOnly(True); l.addWidget(text)
    return w
