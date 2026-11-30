try:
    from .symbol_exporter.plugin import register as _r
    _r()
except ImportError:
    pass
