# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['launch_gui.py'],
    pathex=[],
    binaries=[],
    datas=[('config', 'config'), ('data/json', 'data/json'), ('data/picture', 'data/picture')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt6', 'matplotlib', 'pandas', 'torch', 'sklearn', 'plotly', 'seaborn', 'IPython', 'jupyter', 'black', 'flake8', 'pytest', 'tkinter'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='无人机选点测距系统',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
