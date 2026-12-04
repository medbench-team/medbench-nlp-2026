"""Training and evaluation helpers for the Russian medical NLU benchmark."""

import os

# transformers ≥ 5 downloads optimized kernels from the Hugging Face Hub (e.g. kernels-community/activation)
# and fails on untrusted ones. Spec 012 trains with the reference fp32 implementations, as PR #7 did:
# no code from the Hub runs, and the numerics do not depend on which kernels the Hub serves today.
os.environ.setdefault("USE_HUB_KERNELS", "0")
