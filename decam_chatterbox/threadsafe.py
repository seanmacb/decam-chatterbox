"""Make astropy's warning hook safe to hit from several threads at once.

decam-chatterbox does slow work on background threads (the airmass GIF, the
host-galaxy ranking, the strategy under ``serve``) while the main thread goes
on. astropy's logger, which takes over ``warnings.showwarning`` on import
(as astroquery's does), works out which package raised a warning by looping
over ``sys.modules``. If another thread imports a module during that loop,
the loop raises ``RuntimeError: dictionary changed size during iteration``,
and since it runs inside ``warnings.warn``, the code that only *warned* dies
with it. A real case: gwemopt warning about a skymap header while the
host-ranking thread was importing lsdb took down the pointing selection.

`install` wraps the hook at class level, so every astropy-style logger is
covered, including one imported later: the lookup is retried, and if the
race keeps happening the warning is logged without its origin. A warning
then never becomes an exception.
"""

import logging

__all__ = ["install"]

logger = logging.getLogger(__name__)

_RETRIES = 5


def install() -> bool:
    """Patch ``AstropyLogger._showwarning``. Idempotent.

    Returns
    -------
    patched : `bool`
        False when astropy's logger is not there to patch.
    """
    try:
        from astropy.logger import AstropyLogger
    except ImportError:  # pragma: no cover - astropy is a hard dependency
        return False
    original = AstropyLogger._showwarning
    if getattr(original, "_decam_chatterbox_safe", False):
        return True

    def _showwarning(self, *args, **kwargs):
        for _ in range(_RETRIES):
            try:
                return original(self, *args, **kwargs)
            except RuntimeError as exc:
                if "changed size during iteration" not in str(exc):
                    raise
        # Still racing: log it without the module lookup rather than raise.
        message = args[0] if args else ""
        self.warning(f"{type(message).__name__}: {message}" if isinstance(message, Warning) else str(message))

    _showwarning._decam_chatterbox_safe = True
    AstropyLogger._showwarning = _showwarning
    return True


install()
