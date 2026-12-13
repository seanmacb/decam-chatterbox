"""astropy's warning hook must not turn a warning into an exception when
another thread imports a module mid-warning (decam_chatterbox.threadsafe)."""

import sys
import warnings

from astropy.utils.exceptions import AstropyUserWarning

import decam_chatterbox  # noqa: F401 - installs the patch


class ImportingDuringLookup(dict):
    """sys.modules as another thread's import would leave it: a key added
    while the warning hook is looping over it."""

    def values(self):
        def gen():
            for i, value in enumerate(dict.values(self)):
                if i == 3:
                    self[f"_racing_module_{len(self)}"] = None
                yield value

        return gen()


def test_a_warning_during_an_import_is_logged_not_raised(monkeypatch, caplog):
    from astropy import log
    from astropy.logger import AstropyLogger

    assert getattr(AstropyLogger._showwarning, "_decam_chatterbox_safe", False)
    if not log.warnings_logging_enabled():
        log.enable_warnings_logging()
        monkeypatch.setattr(log, "_showwarning_orig", log._showwarning_orig)
    racy = ImportingDuringLookup(sys.modules)
    monkeypatch.setattr(sys, "modules", racy)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        # Raised RuntimeError before the patch.
        log._showwarning(AstropyUserWarning("cannot be added to FITS Header"), AstropyUserWarning, "x.py", 1)


def test_install_is_idempotent():
    from astropy.logger import AstropyLogger

    from decam_chatterbox.threadsafe import install

    before = AstropyLogger._showwarning
    assert install() and AstropyLogger._showwarning is before
