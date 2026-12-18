"""Двухстадийная рекомендательная система для ритейла с Semantic IDs на основе RQ-VAE."""

import os
import sys

__version__ = "0.1.0"

if sys.platform == "darwin":
    # Колёса torch и faiss-cpu для macOS содержат каждое свою libomp; при загрузке обеих в один
    # процесс он аварийно завершается («OMP: Error #15») или падает с segfault в многопоточных
    # вызовах faiss. Вместе с однопоточным режимом в ``recsys.retrieval.index`` это позволяет
    # им сосуществовать. Linux (включая Docker-образ) использует общую libgomp, и ничего
    # из этого не требуется.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
