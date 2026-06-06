.PHONY: help install test lint format build clean

help:
	@echo "常用命令: install / test / lint / format / build / clean"

install:
	pip install -r requirements.txt
	pip install -e ".[dev]"
	pip install pytest pytest-cov pre-commit

test:
	pytest --cov=src --cov-report=term-missing

lint:
	black --check src/ tests/
	flake8 src/ tests/

format:
	black src/ tests/

build:
	pyinstaller drone-ranging.spec

clean:
	rm -rf build/ dist/ *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
