import os

# Set before numpy loads: the PC is shared, and a fixed thread count keeps the runs repeatable.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")
