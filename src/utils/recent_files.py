"""最近文件菜单 — 持久化最近 8 个文件路径, 用于文件菜单快速打开。

存储在 QSettings("DroneRanging", "UserPrefs") 中, 与跨平台兼容。
"""
from pathlib import Path
from PySide6.QtCore import QSettings


_MAX_RECENT = 8


class RecentFiles:
    """最近打开文件列表 — 持久化到 QSettings。"""

    def __init__(self, key: str = "general/recent_files", max_count: int = _MAX_RECENT):
        self._key = key
        self._max = max_count
        self._settings = QSettings("DroneRanging", "UserPrefs")

    def list(self) -> list[str]:
        """返回最近文件路径列表 (最新在前)。"""
        raw = self._settings.value(self._key, [])
        if isinstance(raw, str):
            return [raw] if raw else []
        if not isinstance(raw, list):
            return []
        return [p for p in raw if isinstance(p, str) and Path(p).exists()]

    def add(self, path: str):
        """添加文件路径到最近列表, 移到最前, 去重, 截断到 max_count。"""
        path = str(Path(path).resolve())
        existing = self.list()
        if path in existing:
            existing.remove(path)
        existing.insert(0, path)
        existing = existing[:self._max]
        self._settings.setValue(self._key, existing)

    def clear(self):
        self._settings.remove(self._key)
