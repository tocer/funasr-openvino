# -*- encoding: utf-8 -*-
from pathlib import Path
import setuptools


def get_readme():
    root_dir = Path(__file__).resolve().parent
    readme_path = str(root_dir / "README.md")
    try:
        with open(readme_path, "r", encoding="utf-8") as f:
            readme = f.read()
    except FileNotFoundError:
        readme = "FunASR OpenVINO Runtime"
    return readme


MODULE_NAME = "funasr_openvino"
VERSION_NUM = "0.1.0"

setuptools.setup(
    name=MODULE_NAME,
    version=VERSION_NUM,
    platforms="Any",
    url="https://github.com/tocer/funasr-openvino",
    author="Speech Lab of DAMO Academy, Alibaba Group",
    author_email="funasr@list.alibaba-inc.com",
    description="FunASR: OpenVINO-based inference runtime for Intel GPU optimization",
    license="MIT",
    long_description=get_readme(),
    long_description_content_type="text/markdown",
    include_package_data=True,
    install_requires=[
        "openvino>=2024.0.0",
        "librosa",
        "scipy",
        "numpy<=1.26.4",
        "kaldi-native-fbank",
        "PyYAML>=5.1.2",
        "jieba",
        "sentencepiece",
    ],
    extras_require={
        "nncf": ["nncf>=2.0.0"],
    },
    packages=[MODULE_NAME, f"{MODULE_NAME}.utils"],
    keywords=["funasr,asr,openvino,intel-gpu"],
    classifiers=[
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
)
