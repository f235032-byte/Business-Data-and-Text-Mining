from .ui import *

def build(a):
    w,l=page()
    l.addWidget(heading('Held-out model evaluation'))
    l.addWidget(subtext('Compare the four trained classifiers and inspect confusion matrices for the full test set and language-wise subsets.'))

    t=table(); l.addWidget(t)
    cols=['accuracy','precision_macro','recall_macro','f1_macro','f1_weighted']
    d=a.results[['model','validation_f1_macro']+cols].copy(); d.model=d.model.map(NAMES)
    for c in d.columns[1:]: d[c]=d[c].map(lambda v:f'{v:.2%}')
    fill(t,d); t.setMaximumHeight(165)

    row=QHBoxLayout(); model=combo(list(NAMES.values())); lang=combo(['All']+LANGUAGES); row.addWidget(model); row.addWidget(lang); l.addLayout(row)
    f,c=chart(); l.addWidget(c,1)
    info=QLabel(); info.setWordWrap(True); info.setObjectName('subtext'); l.addWidget(info)
    report=table(); l.addWidget(report); report.setMaximumHeight(145)

    def refresh(*_):
        name=list(NAMES)[model.currentIndex()]; la=lang.currentText(); cm=np.array(a.matrices[name][la])
        f.clear(); ax=f.add_subplot()
        ax.imshow(cm,cmap=BEIGE_CMAP)
        ax.set_xticks(range(3),LABELS); ax.set_yticks(range(3),LABELS)
        ax.set(xlabel='Predicted',ylabel='Actual')
        style_axes(ax, f'Confusion Matrix — {model.currentText()} ({la})')
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else PALETTE['dark'],fontweight='bold')
        c.draw_idle()
        r=a.reports[name][la]
        fill(report,pd.DataFrame({k:r[k] for k in LABELS}).T.rename_axis('Class').reset_index().round(3))
        info.setText(f'Correct: {np.trace(cm)} / {cm.sum()} | Neutral recall: {r["Neutral"]["recall"]:.2%} | Selected model: {NAMES[a.meta["best_model"]]} (validation macro F1).')

    model.currentTextChanged.connect(refresh); lang.currentTextChanged.connect(refresh); refresh()
    return w
