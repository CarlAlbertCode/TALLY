from setuptools import find_namespace_packages, setup

setup(
    name="tally",
    version="1.0.0",
    description="TALLY: orthogonal transport for length generalization in gated DeltaProduct",
    license="Apache-2.0",
    license_files=("LICENSE", "NOTICE"),
    python_requires=">=3.10",
    packages=find_namespace_packages(include=("zoology", "zoology.*")),
    install_requires=["numpy", "einops", "tqdm", "pydantic", "flash-linear-attention", "matplotlib"],
)
