"""Benchmarks: a self-contained module behind a local web page.

The terminal UI only creates a BenchServer and calls start()/stop(); the
module reaches models through the model provider's HTTP API, so it cannot
interfere with engines, the provider or the UI state.
"""
from .server import BenchServer

__all__ = ["BenchServer"]
