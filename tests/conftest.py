"""Shared configuration for the Beamax test suite."""

import os
from pathlib import Path

import jax

# Most of the suite's time is spent compiling small XLA programs. Reuse them
# across runs and pytest-xdist workers with JAX's persistent compilation cache.
# Set JAX_COMPILATION_CACHE_DIR to move the cache, or
# BEAMAX_TEST_COMPILATION_CACHE=0 to compile everything afresh.
if os.environ.get("BEAMAX_TEST_COMPILATION_CACHE", "1") != "0":
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR") or str(
        Path(__file__).resolve().parents[1] / ".jax_cache"
    )
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
