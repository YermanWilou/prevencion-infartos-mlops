"""setup.py — Empaquetado del proyecto (permite `pip install -e .`)."""

from pathlib import Path

from setuptools import find_packages, setup

ROOT_DIR = Path(__file__).resolve().parent


def _read_requirements() -> list[str]:
    requirements_path = ROOT_DIR / "requirements.txt"
    with open(requirements_path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


setup(
    name="prevencion-infartos",
    version="1.0.0",
    description=(
        "Pipeline MLOps para predicción de riesgo de infarto en asegurados " "de Garces Fruit Salud"
    ),
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.11",
    install_requires=_read_requirements(),
)
