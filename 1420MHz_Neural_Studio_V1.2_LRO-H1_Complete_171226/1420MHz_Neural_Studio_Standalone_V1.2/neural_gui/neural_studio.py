# SPDX-License-Identifier: AGPL-3.0-only
# Part of 1420MHz Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""1420MHz Neural Studio Standalone - runs the 1420MHz Neural Studio flowgraph without GNU Radio.

Author: Andrew Thornett, with the assistance of Claude AI (Anthropic).
This launcher and the engine (grlite) come from 1420MHz Galaxy Studio Standalone V1.6 / RadioScope Standalone
(Andrew Thornett).

Usage:
    python neural_studio.py [flowgraph.grc]      start 1420MHz Neural Studio
    python neural_studio.py --small-blocks       start the small blocks version
    python neural_studio.py --selftest           check the installation, the neural network and the stacked-spectra
                                                 view, then exit
    python neural_studio.py --check              list which packages are available
"""
import os
import sys
import time
import argparse
import datetime
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, 'grlite', 'compat'))   # gnuradio / pmt stand-ins
sys.path.insert(0, HERE)

DEFAULT_GRC = os.path.join(ROOT, '1420MHz_Neural_Studio_V1.2.grc')
SMALL_BLOCKS_GRC = os.path.join(ROOT, '1420MHz_Neural_Studio_V1.2_small_blocks.grc')
VERSION = 'V1.2 BETA (17 Dec 2026)'
os.environ['EZRA_GUI_STANDALONE'] = '1'   # the Manuals window opens at the Standalone manual


def log_dir():
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~/.local/share')
    d = os.path.join(base, 'Neural_Studio')
    os.makedirs(d, exist_ok=True)
    return d


class _Tee(object):
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass

    def flush(self):
        pass


def setup_logging():
    fn = os.path.join(log_dir(), 'neural_studio.log')
    fh = open(fn, 'w', encoding='utf-8', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)
    print('1420MHz Neural Studio %s  -  %s  -  Python %s' % (VERSION, datetime.datetime.now().isoformat(timespec='seconds'),
                                                            sys.version.split()[0]))
    print('Copyright (C) 2026 Andrew Thornett. Free software under the GNU AGPL-3.0, with ABSOLUTELY NO WARRANTY;'
          ' see LICENSE.txt and LICENSING.txt.')
    print('EXPERIMENTAL machine-learning project: the networks learn from limited data, and their results are')
    print('approximations that can be wrong - not new measurements of the Milky Way. See DISCLAIMER.txt.')
    print('Log file:', fn)
    return fn


ESSENTIAL = ('numpy', 'scipy', 'yaml', 'PyQt5', 'matplotlib')      # 1420MHz Neural Studio cannot start without these
OPTIONAL = (('torch', 'training the networks and the Milky Way analysis'), ('astropy', 'the Milky Way analysis, FITS files'),
            ('plotly', 'the interactive 3D maps'), ('docx', 'the Word report (python-docx)'),
            ('pyqtgraph', 'not needed'))


def gui_test():
    """Opens and closes a Qt window off-screen, to show that the window can start."""
    try:
        from PyQt5 import QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['neural-studio-check'])
        w = QtWidgets.QWidget()
        w.resize(10, 10)
        w.show()
        app.processEvents()
        w.close()
        import matplotlib  # noqa: F401
        return True, ''
    except Exception as ex:
        return False, str(ex)


def check_packages(verbose=True):
    import importlib.util
    ok = {}
    for m, what in [(m, 'essential') for m in ESSENTIAL] + list(OPTIONAL):
        try:
            ok[m] = importlib.util.find_spec(m) is not None
        except Exception:
            ok[m] = False
        if verbose and m != 'pyqtgraph':
            tag = 'OK' if ok[m] else ('MISSING' if m in ESSENTIAL else '--')
            print('  %-11s: %-7s %s' % (m, tag, '' if m in ESSENTIAL else '(' + what + ')'))
    return ok


def selftest():
    """Clean a synthetic drift scan with the built-in network: injected interference must be found, the hydrogen line kept."""
    print('\nSelf-test of the calculations:')
    try:
        import importlib.util
        import yaml
        import numpy as np
        d = yaml.safe_load(open(DEFAULT_GRC, encoding='utf-8'))
        code = [b for b in d['blocks'] if b['name'] == 'ns_core'][0]['parameters']['source_code']
        spec = importlib.util.spec_from_loader('ns_core_selftest', loader=None)
        core = importlib.util.module_from_spec(spec)
        exec(compile(code, 'ns_core', 'exec'), core.__dict__)
        core.load_weights()                          # the built-in network, with its calibrated threshold
        print('  built-in network: flag threshold %.3f' % core.default_threshold())
        rng = np.random.default_rng(1)
        T, C = 300, 256
        ch = np.arange(C)
        t = np.arange(T)[:, None]
        base = 1.0 + 0.2 * np.exp(-0.5 * ((ch - 128) / 40.0) ** 2)
        hi = 0.25 * np.exp(-0.5 * ((ch[None, :] - (120 + 10 * np.sin(t / 60.0))) / 4.0) ** 2)   # drifting hydrogen
        P = base[None, :] * (1 + 0.01 * rng.standard_normal((T, C))) + hi
        truth = np.zeros((T, C), bool)
        P[50:54, 30:34] *= 1.5                       # a short burst
        truth[50:54, 30:34] = True
        for k in range(80):                          # a drifting carrier
            P[150 + k, 200 - k // 2] *= 1.3
            truth[150 + k, 200 - k // 2] = True
        band = np.zeros((T, C), bool)                # hydrogen protection over the line
        band[:, 95:150] = True
        out, mask, info = core.clean_array(np.sqrt(P), 'voltage', True, core.default_threshold(), 21, 0.08, False, band)
        mask = mask | info['bad'][:, None]
        found = mask[truth].mean()
        false = mask[~truth].mean()
        hi_flag = mask[:, 105:136].mean()
        print('  interference found: %.0f%% (should be over 90%%)' % (100 * found))
        print('  clean pixels flagged: %.2f%% (should be under 1%%)' % (100 * false))
        print('  hydrogen line flagged: %.2f%% (should be under 1%%)' % (100 * hi_flag))
        good = found > 0.9 and false < 0.01 and hi_flag < 0.01
        print('  Self-test: %s' % ('OK' if good else 'FAILED'))
        return good
    except Exception:
        traceback.print_exc()
        print('  Self-test: FAILED')
        return False


def stack_selftest():
    """The stacked-spectra view (V1.2): build every stack of a synthetic data set with the stacked_spectra.py built
    into the flowgraph and draw it in 2D and 3D, off-screen."""
    print('\nSelf-test of the stacked-spectra view:')
    try:
        import io
        import types
        import yaml
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        d = yaml.safe_load(open(DEFAULT_GRC, encoding='utf-8'))
        code = [b for b in d['blocks'] if b['name'] == 'ns_scripts'][0]['parameters']['source_code']
        sc = types.ModuleType('ns_scripts_selftest')
        exec(compile(code, 'ns_scripts', 'exec'), sc.__dict__)
        ss = types.ModuleType('ns_stacked_selftest')
        exec(compile(sc.text('stacked_spectra.py'), 'stacked_spectra.py', 'exec'), ss.__dict__)
        rng = np.random.default_rng(2)
        n = 1800
        dec = rng.choice([30.0, 45.0, 60.0], n)
        ra = rng.uniform(0, 360, n)
        l = ra % 360
        b = (dec - 45.0) / 2 + rng.normal(0, 1, n)
        v = np.arange(-200.0, 200.01, 2.0)
        vc = 60 * np.sin(np.radians(l))
        Tobs = 40 * np.exp(-0.5 * ((v[None, :] - vc[:, None]) / 12) ** 2) + 15 * np.exp(-0.5 * (v[None, :] / 8) ** 2)
        Tobs = Tobs * np.exp(-0.5 * (b[:, None] / 6) ** 2) + rng.normal(0, 0.5, Tobs.shape)
        Rg = np.linspace(0, 25, 101)
        ds = dict(root='', label='synthetic', dates='', version='selftest', version_label='self-test', v=v, Tobs=Tobs,
                  Tmod=Tobs * 0.95, Tsys=1.0, l=l, b=b, ra=ra, dec=dec, az=np.full(n, 17.0), el=dec + 20, rfi=None,
                  R0=8.2, V0=236.0, Rcurve=Rg, Vcurve=np.full_like(Rg, 236.0), arms={}, flat_curve=False)
        out = []
        for by in ('l', 'b', 'drift', 'Rt'):
            st = ss.build_stack(ds, stack_by=by)
            f = Figure(figsize=(10, 7))
            ss.plot_2d(st, ax=f.add_subplot(111))
            f.savefig(io.BytesIO(), format='png', dpi=60)          # really draw it
            out.append('%s %d' % (by, len(st['traces'])))
        st = ss.build_stack(ds, stack_by='l', xaxis='distance', tilt=0.3)
        f = Figure(figsize=(10, 7))
        ss.plot_2d(st, ax=f.add_subplot(111))
        f = Figure(figsize=(10, 7))
        ax = f.add_subplot(111, projection='3d')
        for t in st['traces']:
            ax.plot(st['x'], np.full(len(st['x']), t['pos']), np.nan_to_num(t['obs']))
        f.savefig(io.BytesIO(), format='png', dpi=60)
        print('  traces per stack: %s; distance axis with tilt and a 3D view drawn' % ', '.join(out))
        print('  Stacked spectra (stacked_spectra %s): OK' % ss.MODULE_VERSION)
        return True
    except Exception:
        traceback.print_exc()
        print('  Stacked spectra: FAILED')
        return False


BUNDLED_GRC_SHA256 = {'1420MHz_Neural_Studio_V1.2.grc': 'e3b5f65063beae982b1f188736de98e4ebc779337be8ed84d0a32a1a540e2db4', '1420MHz_Neural_Studio_V1.2_small_blocks.grc': '2c278e20dfcdf03258d44953f7c5e98ef91940727e2a0f35cbcfed24487a4a2b'}      # written by the package build


def grc_trust(path):
    """(trusted, reason): True only for the flowgraphs shipped with this program, unchanged."""
    import hashlib
    name = os.path.basename(path)
    want = BUNDLED_GRC_SHA256.get(name)
    if not want or os.path.normcase(os.path.dirname(os.path.abspath(path))) != os.path.normcase(ROOT):
        return False, 'This is not one of the flowgraphs shipped with 1420MHz Neural Studio.'
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    if h.hexdigest() != want:
        return False, 'This flowgraph has been changed since it was shipped (its SHA-256 differs).'
    return True, ''


def main():
    ap = argparse.ArgumentParser(description='1420MHz Neural Studio Standalone - 1420MHz Neural Studio without GNU Radio')
    ap.add_argument('grc', nargs='?', default=DEFAULT_GRC)
    ap.add_argument('--small-blocks', action='store_true', help='start the small blocks version')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.small_blocks:
        a.grc = SMALL_BLOCKS_GRC
    setup_logging()
    if a.check or a.selftest:
        print('Packages:')
        ok = check_packages()
        missing = [m for m in ESSENTIAL if not ok.get(m)]
        good = not missing
        if missing:
            print('\n  MISSING essential packages: %s - 1420MHz Neural Studio cannot start without them.' % ', '.join(missing))
        headless = sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or
                                                             os.environ.get('WAYLAND_DISPLAY') or
                                                             os.environ.get('QT_QPA_PLATFORM'))
        if not missing and headless:
            print('  Window test : skipped - no display (run the check on the desktop to test the window)')
        elif not missing:
            gok, gerr = gui_test()
            print('  Window test : %s' % ('OK' if gok else 'FAILED - %s' % gerr))
            good = good and gok
        if a.selftest and not missing:
            good = selftest() and good
            good = stack_selftest() and good
        print('\nAll done.' if good else '\nThe check FAILED - see the lines marked MISSING or FAILED above.')
        return 0 if good else 1
    if not os.path.exists(a.grc):
        print('Flowgraph not found:', a.grc)
        return 2
    trusted, why = grc_trust(a.grc)
    try:
        import matplotlib
        matplotlib.use('Qt5Agg')
    except Exception:
        pass
    from PyQt5 import Qt, QtCore, QtWidgets
    try:
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    except Exception:
        pass
    app = Qt.QApplication(sys.argv)
    app.setApplicationName('1420MHz Neural Studio')
    app.setStyle('Fusion')
    if not trusted:
        # a .grc file is a program - its Python blocks and snippets run when it is opened
        r = QtWidgets.QMessageBox.warning(
            None, '1420MHz Neural Studio', '%s\n\n%s\n\nA .grc flowgraph contains Python code that runs when it '
            'is opened, with your permissions. Only open flowgraphs from people you trust.\n\nOpen it?' % (a.grc, why),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        if r != QtWidgets.QMessageBox.Yes:
            return 0
    from grlite.flowgraph import Flowgraph
    print('Loading', a.grc)
    try:
        fg = Flowgraph(a.grc)
    except SystemExit:
        return 0
    except Exception as ex:
        traceback.print_exc()
        QtWidgets.QMessageBox.critical(None, '1420MHz Neural Studio', 'Could not load the flowgraph:\n\n%s\n\nSee the log '
                                       'file in %s' % (ex, log_dir()))
        return 1
    fg.setWindowTitle(fg.windowTitle() + '   [1420MHz Neural Studio Standalone]')
    fg.start()
    fg.show()
    import signal

    def sig_handler(*args):
        fg.close()
        Qt.QApplication.quit()
    signal.signal(signal.SIGINT, sig_handler)
    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)
    rc = app.exec_()
    fg.stop()
    return rc


if __name__ == '__main__':
    sys.exit(main())
