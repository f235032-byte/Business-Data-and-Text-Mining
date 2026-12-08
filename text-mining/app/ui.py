from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QLineEdit,QPlainTextEdit,QPushButton,QTableWidget,QTableWidgetItem,QHeaderView,QMessageBox,QTabWidget)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
from .backend import LANGUAGES,LABELS

PALETTE={
    "dark":"#695343",
    "medium":"#B99C80",
    "soft":"#DDD0C0",
    "cream":"#F6F1E9",
    "white":"#FFFFFF",
    "accent":"#8B705A",
    "positive":"#8FBC8F",
    "neutral":"#D8B26E",
    "negative":"#C98370",
}
CHART_COLORS=[PALETTE["negative"],PALETTE["neutral"],PALETTE["positive"]]
BEIGE_CMAP=LinearSegmentedColormap.from_list('elegant_beige',[PALETTE['cream'],PALETTE['soft'],PALETTE['medium'],PALETTE['dark']])
NAMES={'naive_bayes':'Multinomial Naive Bayes','logistic_regression':'Logistic Regression','linear_svm':'Linear SVM','random_forest':'Random Forest'}

def page():
    w=QWidget()
    layout=QVBoxLayout(w)
    layout.setContentsMargins(16,16,16,16)
    layout.setSpacing(12)
    return w,layout

def combo(items):
    c=QComboBox(); c.addItems(items); return c

def heading(t):
    l=QLabel(t); l.setObjectName('heading'); return l

def subtext(t):
    l=QLabel(t); l.setObjectName('subtext'); l.setWordWrap(True); return l

def table():
    t=QTableWidget()
    t.setAlternatingRowColors(True)
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    t.verticalHeader().hide()
    t.setWordWrap(True)
    return t

def fill(t,d):
    t.setSortingEnabled(False)
    t.clear()
    t.setColumnCount(len(d.columns))
    t.setHorizontalHeaderLabels([str(c) for c in d.columns])
    t.setRowCount(len(d))
    for i,row in enumerate(d.itertuples(index=False,name=None)):
        for j,v in enumerate(row):
            t.setItem(i,j,QTableWidgetItem(str(v)))
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    if len(d.columns) and d.columns[-1]=="text":
        t.horizontalHeader().setSectionResizeMode(len(d.columns)-1,QHeaderView.Stretch)
    t.setSortingEnabled(True)

def chart():
    f=Figure(figsize=(5,3),layout='constrained',facecolor=PALETTE['white'])
    c=FigureCanvasQTAgg(f)
    return f,c

def style_axes(ax,title=None):
    ax.set_facecolor(PALETTE['white'])
    ax.grid(axis='y',color=PALETTE['soft'],alpha=0.6,linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(PALETTE['soft'])
    ax.tick_params(colors=PALETTE['dark'])
    ax.xaxis.label.set_color(PALETTE['dark'])
    ax.yaxis.label.set_color(PALETTE['dark'])
    if title:
        ax.set_title(title,color=PALETTE['dark'],pad=10,fontsize=11,fontweight='bold')

def action(fn,parent):
    try:
        fn()
    except Exception as e:
        QMessageBox.warning(parent,'Unable to complete',str(e))
