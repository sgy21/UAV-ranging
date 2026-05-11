"""pytest 配置 — 路径注入、共享 fixtures"""
import sys
from pathlib import Path

import pytest

# 将项目根目录加入 sys.path，使测试能导入 src.* 模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def project_root():
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def test_data_dir(project_root):
    return project_root / "data"


@pytest.fixture(scope="session")
def config_dir(project_root):
    return project_root / "config"
