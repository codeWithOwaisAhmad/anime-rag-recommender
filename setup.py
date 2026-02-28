from setuptools import setup,find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="anime-rag-recommender",
    version="0.1",
    author="Owais",
    packages=find_packages(),
    install_requires = requirements,
) 