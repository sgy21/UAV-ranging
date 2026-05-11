"""GUI 应用入口 — 轻量化专业工程工具风格"""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPalette, QColor
from .main_window import MainWindow

STYLESHEET = """
QMainWindow { background-color: #F8F9FA; }
QWidget { font-family: "Segoe UI", "Microsoft YaHei", sans-serif; font-size: 13px; color: #333333; }

QMenuBar { background: #FFFFFF; border-bottom: 1px solid #E8E8E8; padding: 2px 8px; }
QMenuBar::item { padding: 6px 12px; }
QMenuBar::item:selected { background: #E3F2FD; }
QMenu { background: #FFFFFF; border: 1px solid #E0E0E0; padding: 4px; }
QMenu::item { padding: 6px 28px 6px 14px; }
QMenu::item:selected { background: #E3F2FD; color: #1565C0; }
QMenu::separator { height: 1px; background: #E8E8E8; margin: 3px 8px; }

QPushButton {
    border: none; border-radius: 4px; padding: 7px 18px;
    font-size: 13px; text-align: center;
    background: #E0E0E0; color: #666666;
}
QPushButton:disabled { background: #F0F0F0; color: #CCCCCC; }
QPushButton[btn="primary"] { background: #2E7D32; color: #FFFFFF; }
QPushButton[btn="secondary"] { background: #1565C0; color: #FFFFFF; }
QPushButton[btn="danger"] { background: #C62828; color: #FFFFFF; }

QToolBar { background: #FFFFFF; border-bottom: 1px solid #E8E8E8; padding: 3px 8px; spacing: 4px; }
QToolBar QToolButton { background: transparent; border: none; border-radius: 4px; padding: 5px 14px; }

QTabWidget::pane { background: #FFFFFF; border: none; border-top: 1px solid #E8E8E8; }
QTabBar::tab {
    background: transparent; border: none; border-bottom: 2px solid transparent;
    padding: 8px 16px; color: #666666; font-size: 13px;
}
QTabBar::tab:selected { color: #1565C0; border-bottom: 2px solid #1976D2; font-weight: bold; }

QTableWidget {
    background: #FFFFFF; alternate-background-color: #FAFBFC;
    border: none; gridline-color: #F0F0F0;
    selection-background-color: #E3F2FD; selection-color: #333333;
}
QTableWidget::item { padding: 4px 8px; }
QHeaderView::section {
    background: #F5F5F5; border: none; border-bottom: 1px solid #E0E0E0;
    padding: 7px 6px; font-weight: bold; font-size: 12px; color: #555555;
}

QDoubleSpinBox, QSpinBox { background: #FFFFFF; border: 1px solid #D0D0D0; border-radius: 3px; padding: 3px 6px; }
QDoubleSpinBox:focus, QSpinBox:focus { border-color: #90CAF9; }

QGroupBox { background: transparent; border: none; font-weight: bold; color: #333333; padding-top: 14px; }

QSlider::groove:horizontal { background: #E8E8E8; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: #1976D2; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; }

QScrollBar:vertical { background: transparent; width: 7px; border: none; }
QScrollBar::handle:vertical { background: #C0C0C0; border-radius: 3px; min-height: 20px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QScrollBar:horizontal { height: 7px; }
QScrollBar::handle:horizontal { background: #C0C0C0; border-radius: 3px; }

QStatusBar { background: #FAFBFC; border-top: 1px solid #E8E8E8; padding: 3px 12px; font-size: 12px; color: #888888; }
QComboBox { background: #FFFFFF; border: 1px solid #D0D0D0; border-radius: 3px; padding: 3px 8px; }
QLabel[role="hint"] { color: #AAAAAA; font-size: 12px; }
"""


def launch():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#F8F9FA"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#333333"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#333333"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#E3F2FD"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#333333"))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch()
