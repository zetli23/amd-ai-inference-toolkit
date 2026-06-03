from setuptools import setup, find_packages

setup(
    name="amd-ai-toolkit",
    version="0.1.0",
    author="Zein",
    author_email="zeinking08@gmail.com",
    description="High-performance AI inference toolkit optimized for AMD GPUs",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/zeinking08/amd-ai-inference-toolkit",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.36.0",
        "accelerate>=0.25.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "image": ["diffusers>=0.25.0", "Pillow>=10.0.0"],
        "quantization": ["bitsandbytes>=0.41.0", "optimum>=1.16.0"],
        "dev": ["pytest>=7.4.0", "black>=23.0.0", "ruff>=0.1.0"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Hardware",
    ],
    entry_points={
        "console_scripts": [
            "amd-verify=scripts.verify_gpu:main",
        ],
    },
)
