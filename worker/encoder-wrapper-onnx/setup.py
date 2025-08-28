from setuptools import setup, find_packages

setup(
    name='encoder-wrapper-onnx',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='A project that implements an EncoderWrapper model for image processing and ONNX export.',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'torch',
        'torchvision',
        'numpy',
        'Pillow',
        'onnx',
        'onnxruntime'
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)