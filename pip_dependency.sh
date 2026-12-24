cd ~/pymol-open-source-cuda
source venv/bin/activate
cd pymol-open-source_my
python -m pip install -U pip setuptools wheel
python -m pip install "numpy>=2.0" pillow pytest
python -c "import numpy; print(numpy.__version__)"
