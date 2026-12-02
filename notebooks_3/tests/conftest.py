import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The repository (pcl), notebooks_2 (pclx: gradient capture) and notebooks_3 (pclo).
for path in (HERE.parents[1], HERE.parents[1] / 'notebooks_2', HERE.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: the orthogonal round in miniature')


def pytest_sessionstart(session):
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
