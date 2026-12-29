"""Dark SecOps forensic theme and QSS stylesheet for NeuroFence."""

DARK_SECOPS_QSS = """
QMainWindow, QWidget {
    background-color: #0B1120;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
    font-size: 10pt;
}

QGroupBox {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #93C5FD;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    background-color: #0B1120;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
    color: #F8FAFC;
    selection-background-color: #0284C7;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {
    border: 1px solid #38BDF8;
}

QPushButton {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 7px 14px;
    color: #F1F5F9;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #334155;
    border-color: #475569;
}

QPushButton:disabled {
    background-color: #0F172A;
    color: #475569;
    border-color: #1E293B;
}

QPushButton#PrimaryButton {
    background-color: #0284C7;
    border: 1px solid #38BDF8;
    color: #FFFFFF;
}

QPushButton#PrimaryButton:hover {
    background-color: #0369A1;
}

QPushButton#DangerButton {
    background-color: #991B1B;
    border: 1px solid #EF4444;
    color: #FFFFFF;
}

QPushButton#DangerButton:hover {
    background-color: #7F1D1D;
}

QPushButton#SuccessButton {
    background-color: #065F46;
    border: 1px solid #10B981;
    color: #FFFFFF;
}

QPushButton#SuccessButton:hover {
    background-color: #047857;
}

QTabWidget::pane {
    border: 1px solid #1E293B;
    background-color: #111827;
    border-radius: 6px;
}

QTabBar::tab {
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-bottom: none;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    color: #94A3B8;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #111827;
    color: #38BDF8;
    border-color: #334155;
}

QTableWidget {
    background-color: #0F172A;
    alternate-background-color: #131C31;
    gridline-color: #1E293B;
    border: 1px solid #1E293B;
    border-radius: 6px;
    color: #E2E8F0;
}

QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    padding: 6px;
    border: none;
    border-right: 1px solid #334155;
    font-weight: 600;
}

QProgressBar {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    color: #F8FAFC;
    font-weight: 600;
    min-height: 20px;
}

QProgressBar::chunk {
    background-color: #0284C7;
    border-radius: 5px;
}
"""
