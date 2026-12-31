# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""The frequency of each channel of an ezCol file (new in V1.5)."""
import numpy as np


def channels(lo, hi, n, centres=False, tuned=None, band=None):
    """Frequency (MHz) of each channel, from freqMin and freqMax of an ezCol file. ezCol makes a Fourier transform of the whole band, so
    channel n//2 (counted from 0) lies on the tuned frequency and the channels are band/n apart. The header holds the two edges of the
    band, shortened to six figures: 1419.205 becomes 1419.2. So the settings that give this header are looked for, ezCol's own 1420.405
    first. centres: the header holds the first and the last channel instead (files saved by our programs since 29 December 2026)."""
    if lo > 1e5: lo, hi = lo/1e6, hi/1e6                                   # some files give Hz
    if centres or n < 2: return np.linspace(lo, hi, n)
    if hi < lo: return channels(hi, lo, n, False, tuned, band)[::-1]                # a falling scale
    text = lambda c, w: ('%g' % (c - w/2), '%g' % (c - w/2 + w)); head = ('%g' % lo, '%g' % hi); mid, wide = (lo + hi)/2, hi - lo; found = None
    if tuned and band and abs(tuned - mid) < .011 and abs(band - wide) < .021: found = tuned, band
    elif float(head[0]) == lo and float(head[1]) == hi:                    # six figures at most: probably shortened
        W = [q/10 for q in range(1, 201)] + [2.048, 1.024, 1.536, 1.92, 2.56, 2.88, .25] + [q/20 for q in range(1, 401, 2)]; W = [w for w in W if abs(w - wide) < .0101]
        T = [1420.405] + sorted((round(mid + k/1000, 3) for k in range(-10, 11)), key=lambda c: abs(c - mid)); found = next(((c, w) for w in W for c in T if abs(c - mid) < .0101 and text(c, w) == head), None)
    if not found:                                                          # more than six figures: not from ezCol. 1420MHz Drift Scan Studio gives the first and the last
        t = 1.2e-5 if max(len(('%.7f' % q).rstrip('0').split('.')[1]) for q in (lo, hi)) == 5 else 1.2e-6      # channel: then the band with one channel more is a usual one
        usual = lambda w: 2 if min(abs(w - q) for q in [round(w*20)/20, 2.048, 1.024, 1.536, 2.88, .256, .9216]) < t else int(abs(w - round(w, 3)) < t)
        if usual(wide*n/(n - 1)) > usual(wide): return np.linspace(lo, hi, n)
    c, w = found or (mid, wide); return c + (np.arange(n) - n//2)*w/n


def centres_in(line):
    """Does this line of a header say that freqMin and freqMax are the first and the last channel?"""
    return line.startswith('# freqMin and freqMax are the centres') or line.rstrip().endswith('name converted')


def freq_lines(f):
    """The header lines for a file that we save. ezCon puts the first channel at freqMin and the last one at freqMax, so with these two its
    frequencies are right. The speeds in ezCon and ezGal stay about 1.15 km/s too low (2.4 MHz, 256 channels): they take the middle
    between freqMin and freqMax as the hydrogen line at rest."""
    return ['freqMin %.10g freqMax %.10g freqBinQty %d' % (f[0], f[-1], len(f)), CENTRES]


CENTRES = '# freqMin and freqMax are the centres of the first and the last channel'
