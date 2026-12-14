"""Compatibility entry point for hprm.data.embed."""

from .data.embed import SambertEncoder, main, normalize

__all__ = ['SambertEncoder', 'main', 'normalize']


if __name__ == "__main__":
    main()
