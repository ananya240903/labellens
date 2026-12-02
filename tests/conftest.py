"""Settings for the whole test run, applied before any app is created."""

import os

# Every app built in tests uses a throwaway in-memory database, never data/labellens.db.
os.environ.setdefault("LABELLENS_DATABASE_URL", "sqlite://")
# Ordinary tests make a few requests in quick succession; the rate-limit tests
# build their own limiter, so the default here is set out of the way.
os.environ.setdefault("LABELLENS_RATE_PER_MINUTE", "100000")
os.environ.setdefault("LABELLENS_RATE_BURST", "100000")
