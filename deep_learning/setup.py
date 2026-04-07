"""
Setup script for POAF Deep Learning Pipeline.
"""

from setuptools import setup, find_packages

setup(
    name="poaf-dl",
    version="1.0.0",
    description="Deep Learning Pipeline for Post-Operative Atrial Fibrillation Prediction",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "tqdm>=4.65.0",
        "openpyxl>=3.1.0",
    ],
    python_requires=">=3.8",
)

