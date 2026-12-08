"""Run from project root: python -m app.main"""
import sys
from PyQt5.QtWidgets import QApplication,QMainWindow,QTabWidget,QMessageBox
from .backend import Analytics
from . import dataset_summary,text_analytics,sentiment_analytics,model_evaluation,result_interpretation

STYLE="""
QMainWindow, QWidget {
    font-family: Segoe UI;
    font-size: 13px;
    color: #695343;
    background: #F6F1E9;
}
QTabWidget::pane {
    border: 1px solid #DDD0C0;
    background: #F6F1E9;
    border-radius: 10px;
    margin-top: 6px;
}
QTabBar::tab {
    padding: 12px 18px;
    margin-right: 4px;
    background: #DDD0C0;
    color: #695343;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
}
QTabBar::tab:selected {
    background: #695343;
    color: #FFFFFF;
}
QLabel#heading {
    font-size: 22px;
    font-weight: 700;
    color: #695343;
    padding: 6px 0px;
}
QLabel#subtext {
    color: #8B705A;
    padding-bottom: 2px;
}
QPushButton {
    background: #695343;
    color: #FFFFFF;
    padding: 10px 16px;
    border-radius: 8px;
    border: 1px solid #695343;
    font-weight: 600;
}
QPushButton:hover { background: #7A6250; }
QPushButton:pressed { background: #5A4638; }
QLineEdit, QPlainTextEdit, QComboBox, QTableWidget {
    background: #FFFFFF;
    border: 1px solid #DDD0C0;
    border-radius: 8px;
    padding: 6px;
    selection-background-color: #B99C80;
    selection-color: #FFFFFF;
}
QComboBox QAbstractItemView {
    background: #FFFFFF;
    selection-background-color: #DDD0C0;
    selection-color: #695343;
}
QHeaderView::section {
    background: #DDD0C0;
    color: #695343;
    padding: 7px;
    border: none;
    border-right: 1px solid #F6F1E9;
    font-weight: 600;
}
QTableWidget {
    alternate-background-color: #F6F1E9;
    gridline-color: #EEE5DA;
}
QScrollBar:vertical {
    background: #F6F1E9;
    width: 12px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #B99C80;
    min-height: 24px;
    border-radius: 6px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
"""

def main():
    app=QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    try:
        a=Analytics()
        window=QMainWindow()
        window.setWindowTitle('Multilingual Sentiment Analysis | FAST NUCES | Group 01')
        window.resize(1280,860)
        tabs=QTabWidget()
        window.setCentralWidget(tabs)
        for title,module in [('Dataset Summary',dataset_summary),('Text Analytics',text_analytics),('Sentiment Analytics',sentiment_analytics),('Model Evaluation',model_evaluation),('Result Interpretation',result_interpretation)]:
            tabs.addTab(module.build(a),title)
        window.show()
        return app.exec_()
    except Exception as e:
        QMessageBox.critical(None,'Startup error',str(e))
        return 1

if __name__=='__main__':
    sys.exit(main())
