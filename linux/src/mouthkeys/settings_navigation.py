"""Build the Settings window sidebar and page selector."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QListWidget, QVBoxLayout, QWidget


def settings_navigation(icon_path: str) -> tuple[QWidget, QListWidget]:
    sidebar = QWidget()
    sidebar.setObjectName("sidebar")
    sidebar.setFixedWidth(220)
    navigation = QVBoxLayout(sidebar)
    navigation.setContentsMargins(20, 28, 20, 20)
    navigation.setSpacing(12)
    mark = QLabel()
    mark.setPixmap(
        QPixmap(icon_path).scaled(
            64,
            64,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    )
    navigation.addWidget(mark)
    brand = QLabel("MOUTHKEYS")
    brand.setObjectName("brand")
    navigation.addWidget(brand)
    tagline = QLabel("WICKED FAST VOICE TO TEXT")
    tagline.setObjectName("placard")
    navigation.addWidget(tagline)
    navigation.addSpacing(28)
    pages = QListWidget()
    pages.setObjectName("navigation")
    pages.addItems(
        [
            "History",
            "App Settings",
            "Custom Dictionary",
            "File Transcription",
            "Stats",
            "Backup",
            "Help & Diagnostics",
            "AI Prompts",
            "Command / Edit",
            "Getting Started",
            "Learning & Vocabulary",
            "Microphone",
        ]
    )
    navigation.addWidget(pages)
    footer = QLabel("LOCAL DICTATION  /  LINUX")
    footer.setObjectName("placard")
    navigation.addWidget(footer)
    return sidebar, pages
