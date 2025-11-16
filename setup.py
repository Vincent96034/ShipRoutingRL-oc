from setuptools import setup, find_packages


def read_requirements():
    with open("requirements.txt") as f:
        return f.read().splitlines()


setup(
    name="thesis-core",
    version="0.1.0",
    packages=find_packages(include=["core", "core.*"]),
    install_requires=read_requirements(),
)
