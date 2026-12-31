# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 8: build the HTML report (report/index.html) from the computed JSON results and figures."""
import os, json, html, shutil
import numpy as np
from galaxy_model import BEAM_FWHM
from not_measured import FROM_ADOPTED, RULE, as_html
from placement import track_decs

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "cache"); FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "report")
shutil.rmtree(os.path.join(OUT, "img"), ignore_errors=True); os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(C, n), encoding="utf-8"))
res, cl, rfi, val, beam = J("results.json"), J("classic.json"), J("rfi_stats.json"), J("validation.json"), J("beam.json")
from version import tag as _vtag, VERSION_RELEASE as VREL, today as _vtoday
VTAG = _vtag(); VDATE = f"{_vtoday()[:2]}/{_vtoday()[2:4]}/20{_vtoday()[4:]}"
import numpy as _np
_pix = _np.load(os.path.join(HERE, "cache", "pix.npz"))
DECS = track_decs(_pix); NPIX = len(_pix["dec"])
nnr = J("rfi_nn_stats.json") if os.path.exists(os.path.join(HERE, "cache", "rfi_nn_stats.json")) else None
gst = J("grid_stats.json") if os.path.exists(os.path.join(HERE, "cache", "grid_stats.json")) else dict(kept=53443, total=53509)
GST_KEPT = f"{gst['kept']:,}"
nn_note = (f"The network flags {nnr['pixel_flag_percent']:.3f}% of pixels and {nnr['broadband_spectra']} whole spectra "
           f"(the classical flagger: {nnr.get('classical_pixel_flag_percent', 0):.3f}% and {nnr.get('classical_broadband_spectra', 0)}); "
           f"the worst day is {nnr['worst_files'][0][0][:6]} ({nnr['worst_files'][0][1]:.2f}%). ") if nnr else ""
e = html.escape


def img(name, alt):
    """Copy the PNG next to the report (report/img/) and reference it by relative path."""
    import shutil
    srcp = name if os.path.isabs(name) else os.path.join(FIG, name)
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    rel = "img/" + os.path.basename(srcp)
    shutil.copyfile(srcp, os.path.join(OUT, rel))
    return f'<figure class="plate"><img src="{rel}" alt="{e(alt)}" loading="lazy"></figure>'


AD = res["adopted"]; V0, V0E = AD["V0_kms"]; M0, M0E = AD["mass_inside_R0_Msun"]
fits = res["fits"]; held = [h for h in res["held_values"] if h["sound"]]
best = next(f for f in fits if f["name"] == res["best_fit"])
nice = lambda n: "Fit " + n[len("galaxy_nn_seed"):] if n.startswith("galaxy_nn_seed") else n
fit_rows = "".join(f"<tr><td>{e(nice(f['name']))}{' (best)' if f is best else ''}</td><td>free, from {'the published curve and thickness' if int(f['name'][14:]) % 2 else 'random numbers'}</td>"
                   f"<td class='n'>{f['misfit']:.4f}</td><td class='n'>{f['misfit_held_back']:.4f}</td><td class='n'>{f['steps']:,}</td>"
                   f"<td>{'yes' if f['settled'] else 'no'}</td><td>{'yes' if f['sound'] else 'NO: not used'}</td></tr>" for f in fits)
held_rows = "".join(f"<tr><td>{'half-thickness near the Sun' if h['half_thickness_pc'] else 'slope of the outer rotation curve'}</td>"
                    f"<td class='n'>{(str(round(h['half_thickness_pc'])) + ' pc') if h['half_thickness_pc'] else format(h['outer_slope_kms_per_kpc'], '+g') + ' km/s per kpc'}</td>"
                    f"<td class='n'>{h['total_above_best']:+.4f}</td><td>{'yes' if h['settled'] else 'no'}</td></tr>"
                    for h in sorted(held, key=lambda h: (h['half_thickness_pc'] is None, h['half_thickness_pc'] or h['outer_slope_kms_per_kpc'])))
held_html = (f"""<h3>What happens when one quantity is held at a set value</h3>
<p>Everything else was free to adjust. If the misfit hardly rises when a quantity is held at very different values, the recordings do not measure it. The misfit itself is about {best['misfit']:.3f}. A minus sign means a better match than the best free fit.</p>
<div class="scroll"><table><thead><tr><th>Held</th><th class="n">at</th><th class="n">misfit above the best free fit</th><th>settled</th></tr></thead><tbody>{held_rows}</tbody></table></div>"""
             if held else "<p>Run <code>python held_values.py</code> to hold the thickness and the outer curve at set values and see how little the match changes.</p>")

headline = "Hydrogen in the Milky Way, recorded with one small telescope: what the spectra show, and what they do not measure"
_hv = os.path.join(HERE, "cache", "hvc.json")
hvc_n = json.load(open(_hv, encoding="utf-8")).get("n_hvc_pixels", "few") if os.path.exists(_hv) else "few"
GAL = os.path.join(FIG, "gallery")
gal_index = json.load(open(os.path.join(GAL, "index.json"), encoding="utf-8")) if os.path.exists(os.path.join(GAL, "index.json")) else []
gallery_html = "".join(
    f'<article class="gi" id="g{i + 1}"><h3>{i + 1}. {e(g["title"])}</h3>{img(os.path.join(GAL, g["file"]), g["title"])}<p class="cap">{e(g["caption"])}</p></article>'
    for i, g in enumerate(gal_index))
gallery_toc = "".join(f'<a href="#g{i + 1}">{i + 1}. {e(g["title"])}</a>' for i, g in enumerate(gal_index))
src = {}
for k in ["sun_combined", "rfi_report", "lv_diagram", "classic_csc_terminal", "fits_compared", "model_vs_data"]:
    src[k] = img(k + ".png", k.replace("_", " "))

disc_html = ""
if os.path.exists(os.path.join(HERE, "figures", "milky_way_disc.png")):
    arms = J("arms.json") if os.path.exists(os.path.join(C, "arms.json")) else {}
    oa = arms.get("outer_arm", {}); pa = arms.get("perseus", {}); sl = arms.get("sagittarius_tangent_l")
    sag_txt = (f"<b>Sagittarius arm</b> (possible, not certain): extra gas at the terminal velocity for l ≈ {sl[0]:.0f}–{sl[1]:.0f}°, which may be the arm's tangent. Every Galaxy model that matches about equally well leaves extra gas there."
               if sl else "<b>Sagittarius arm</b>: not found. The Galaxy models do not agree on any extra gas at the terminal velocity.")
    import statistics as _st
    disc_html = f"""<section class="band" id="disc"><div class="wrap">
<h2>Map of the disc: the arms in your data, with the numbers</h2>
{img(os.path.join(HERE, "figures", "milky_way_disc.png"), "annotated face-on map of the Milky Way disc")}
<p class="cap">The disc viewed from the north Galactic pole. The arms are drawn only where your spectra show an emission ridge near b = 0, placed with kinematic distances from a flat rotation curve at 236 km/s.
<b>Outer arm</b>: a continuous ridge from l = {oa.get('l', [36])[0]:.0f}° to {oa.get('l', [86])[-1]:.0f}° at {oa.get('v', [-44])[0]:.0f} to {oa.get('v', [-74])[-1]:.0f} km/s, i.e. gas on the far side of the first quadrant at {min(oa.get('R_flat', [12])):.1f} to {max(oa.get('R_flat', [12])):.1f} kpc from the Galactic centre.
<b>Perseus arm</b>: a ridge at ≈ −52 km/s for l = {pa.get('l', [118])[0]:.0f}–{pa.get('l', [128])[-1]:.0f}°, kinematic distance ≈ {_st.median(pa.get('d_flat', [4.3])):.1f} kpc (parallaxes give ≈2 kpc; the arm's streaming motion is well known to inflate kinematic distances).
{sag_txt}
<b>Local arm</b>: the bright gas near 0 km/s in all directions.
The background is your own hydrogen, placed by its velocity. {RULE} The panel on the left lists what these recordings do not measure.</p>
{img(os.path.join(HERE, "figures", "arm_ridges_lv.png"), "emission ridges in the longitude-velocity diagram") if os.path.exists(os.path.join(HERE, "figures", "arm_ridges_lv.png")) else ""}
<p class="cap">Where the arms come from. Left: your plane spectra as a longitude–velocity diagram, with the ridges picked out automatically. Right: what remains after subtracting the smooth neural model; red is gas the model lacks. Most of that changes from fit to fit. A Sagittarius arm would sit just under the terminal velocity.
The Galactic bar, the Scutum–Centaurus and Norma arms lie at l &lt; 32°, below your southern limit, so they are not in this data; the bar is outlined from the literature for orientation only.</p>
</div></section>
"""

arms3d_html = ""
if os.path.exists(os.path.join(HERE, "figures", "arms3d_oblique.png")) and os.path.exists(os.path.join(C, "arms3d.json")):
    a3 = J("arms3d.json")["summary"]
    so = a3.get("outer_arm", {})
    _rows = J("arms3d.json")["rows"].get("outer_arm", [])
    _good = [r for r in _rows if r["good"]]
    _dist = [r["d"] for r in _rows] or [10, 20]
    o_txt = (f"<b>Outer arm</b>: {so.get('n_good', 0)} of {so.get('n_all', 0)} longitudes are usable. Its height goes from {min(r['z_pc'] for r in _good):+.0f} pc to {max(r['z_pc'] for r in _good):+.0f} pc "
             f"(plus is north of the plane). At its distance an error of 1° in latitude is {1e3 * min(_dist) * np.radians(1):.0f} to {1e3 * max(_dist) * np.radians(1):.0f} pc, so these are rough values. ") if so.get("height_measured") else ""
    n_txt = " ".join(f"<b>{nm}</b>: {e(a3[k].get('note', ''))}." for k, nm in (("perseus", "Perseus arm"), ("sagittarius", "Sagittarius arm")) if k in a3 and not a3[k].get("height_measured"))
    f3 = lambda n: img(os.path.join(HERE, "figures", n), n.replace("_", " ").replace(".png", ""))
    arms3d_html = f"""<section class="band" id="arms3d"><div class="wrap">
<h2>The arms in 3D</h2>
<p>Each arm's gas was placed in three dimensions: its velocity gives the distance (flat rotation curve), and its latitude gives the height above the plane. The way an arm's emission changes across the tracks' latitudes gives its height, where the tracks cross the plane. Heights are exaggerated ×5 in the pictures. The plane is drawn flat, because the warp and the thickness of the layer are not measured.
An <a href="milky_way_arms_3d.html">interactive 3D version</a> (rotate and zoom in any browser) is saved as <code>figures/milky_way_arms_3d.html</code>.</p>
{f3("arms3d_oblique.png")}
<p class="cap">Your hydrogen gas in 3D. Coloured dots are the gas that belongs to each arm. The thick tube is the Outer arm at its measured height. Dashed lines are arms whose height is not measured, drawn in the plane.</p>
{f3("arms3d_views.png")}
<p class="cap">The same scene from above, from two edge-on directions and from beyond the outer disc.</p>
{f3("arms3d_heights.png")}
<p class="cap">How the heights are measured. {o_txt}{n_txt} No arm's thickness is resolved: each is thinner than the 14.7° beam can show.</p>
</div></section>
"""

# ---- stacked spectra (V1.3, stacked_spectra.py via step9): copy the 3D pages, animation and CSVs next to the report
stack_html = ""
STK = os.path.join(FIG, "stacked")
if os.path.exists(os.path.join(STK, "index.json")):
    sidx = json.load(open(os.path.join(STK, "index.json"), encoding="utf-8"))
    os.makedirs(os.path.join(OUT, "stacked"), exist_ok=True)
    for f_ in sidx.get("html", []) + sidx.get("csv", []) + ([sidx["gif"]] if sidx.get("gif") else []):
        if os.path.exists(f_):
            shutil.copyfile(f_, os.path.join(OUT, "stacked", os.path.basename(f_)))
    by = {it["name"]: it for it in sidx["items"]}
    fig_ = lambda n: (img(by[n]["png"], by[n]["title"]) + f'<p class="cap"><b>{e(by[n]["title"])}.</b> {e(by[n]["caption"])}</p>') if n in by else ""
    lk = lambda f_, t_: f'<a href="stacked/{f_}">{t_}</a>' if os.path.exists(os.path.join(OUT, "stacked", f_)) else ""
    stack_html = f"""<section class="band" id="stacked"><div class="wrap">
<h2>Stacked spectra: position in the Galaxy against hydrogen-line power</h2>
<p>Like a stack of NMR spectra, each trace below is one averaged HI spectrum, drawn a little higher than the one in front of it and hiding the ones behind,
so that the spiral arms appear as ridges running through the stack. Solid lines are the observed (RFI-cleaned) spectra, dashed lines the neural model's.
The same views stacked by latitude, by drift-scan order and by tangent-point radius, and against kinematic distance, are in the plot gallery.
Interactive 3D versions (rotate; switch lines, filled ribbons or a surface; colour by position or power; click a trace to open that spectrum):
{lk("stacked_l_3d.html", "by longitude")} · {lk("stacked_b_3d.html", "by latitude")} · {lk("stacked_drift_3d.html", "drift-scan order")} · {lk("stacked_Rt_3d.html", "tangent-point radius")}.
Animation stepping through the stack: {lk("stacked_l_animation.gif", "stacked_l_animation.gif")}. The plotted numbers are in <code>stacked/*.csv</code>.
Make other views with <code>python stacked_spectra.py --stack-by b --x distance --tilt 0.3</code> (see <code>--help</code>).</p>
{fig_("stacked_l")}
{fig_("stacked_l_tilt")}
{fig_("stacked_l_3d")}
{fig_("stacked_compare_map1_map2")}
</div></section>
"""

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milky Way hydrogen, LRO-H1 {VTAG}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@500;800&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a research write-up for a radio-astronomy society
   IDEA an observatory report: night ground, findings first, figures as white printed plates
   PICTURE the disc map, then supporting plates
   COLOUR night navy ground, white plates, hydrogen-glow amber accent, cool cyan for model
   TYPE Red Hat Display 800 + Red Hat Text
   LAYOUT finding + key figures across top, law table, then plates full width; single column on phones */
:root{{color-scheme:dark;--bg:#0b1433;--ink:#e9edf8;--mute:#aeb8d6;--acc:#f7b84b;--cy:#4fc1c6;--rule:#26335f;--panel:#111c44}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(28px,4vw,56px) max(5vw,16px)}}
.wrap{{max-width:1240px;margin:0 auto}}
h1{{font:800 clamp(32px,4.6vw,50px)/1.05 "Red Hat Display",sans-serif;letter-spacing:-.02em;margin:0 0 14px;text-wrap:balance}}
h2{{font:800 clamp(22px,2.6vw,30px)/1.15 "Red Hat Display",sans-serif;margin:0 0 12px;text-wrap:balance}}
p{{max-width:72ch}}
.lede{{font-size:18px;color:var(--ink)}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(10.5em,1fr));gap:1px;background:var(--rule);border:1px solid var(--rule);margin:24px 0 0}}
.figs div{{background:var(--panel);padding:14px 16px}}
.figs b{{display:block;font:800 clamp(24px,3vw,34px)/1.1 "Red Hat Display",sans-serif;color:var(--acc);white-space:nowrap}}
.figs span{{color:var(--mute);font-size:14px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:15px}}
th,td{{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid var(--rule)}}
th{{color:var(--mute);font-weight:600}}
td.eq{{font-family:"Red Hat Text",sans-serif;color:var(--cy);min-width:16em}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}}
.plate{{margin:18px 0 8px;background:#fff;padding:10px;border-radius:4px}}
.plate img{{display:block;width:100%;height:auto}}
.cap{{color:var(--mute);font-size:15px;max-width:90ch}}
nav{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:15px}}
nav a{{color:var(--acc);text-decoration:none}}nav a:hover{{text-decoration:underline}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:28px}}
code{{overflow-wrap:anywhere;color:var(--acc)}}
ul{{padding-left:1.2em}}li{{margin:4px 0}}
.gi{{margin:34px 0 0}}.gi h3{{font:800 20px/1.2 "Red Hat Display",sans-serif;margin:0}}
.toc{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:4px 18px;padding:10px 0;font-size:15px}}.toc a{{color:var(--acc);text-decoration:none}}
summary{{cursor:pointer;color:var(--acc);min-height:44px;display:flex;align-items:center}}
.note{{border-left:3px solid var(--acc);padding:2px 0 2px 14px;color:var(--mute)}}
@media(max-width:600px){{table{{font-size:13px}}th,td{{padding:7px 5px}}td.eq{{min-width:12em}}}}
</style></head><body>
<header class="band"><div class="wrap">
<h1>{headline}</h1>
<p class="note"><b>Experimental machine-learning analysis.</b> The networks learned from limited data (one small telescope), and everything below is an approximation that can be wrong: it is not an authoritative account of the Milky Way, nor a new measurement of it. Agreement with established results checks the method; disagreement most likely comes from the method or the data. See the established hydrogen surveys and the peer-reviewed literature.</p>
<p class="lede">LRO-H1 drift scans from January to November 2024 ({len(DECS)} declination tracks, Dec {DECS[0]:+.1f}° to {DECS[-1]:+.1f}°) were calibrated, checked for interference, and matched by a neural Galaxy model seen through the telescope's own 14.7° beam. {RULE} <a href="#notmeasured" style="color:var(--acc)">What is not measured</a>, and why, comes first below.</p>
<div class="figs">
<div><b>{GST_KEPT}</b><span>spectra, in {val['pixels_fitted'] + val['pixels_held_back']:,} fitted and held-back sky pixels of {NPIX:,}</span></div>
<div><b>{BEAM_FWHM:.1f}°</b><span>width of the telescope's beam, from the Sun</span></div>
<div><b>3 arms</b><span>Outer, Perseus and Local, and possibly the Sagittarius arm</span></div>
<div><b>R² = {val['R2']:.2f}</b><span>share of the spectra's variance that the best model matches</span></div>
<div><b>{V0:.0f} km/s</b><span>speed of the Sun's orbit: adopted from Sgr A*, not measured here</span></div>
</div></div></header>
<nav class="band" style="padding-block:0 8px"><div class="wrap"><nav><a href="#notmeasured">Not measured</a><a href="#disc">Disc map</a><a href="#arms3d">3D arms</a><a href="#stacked">Stacked spectra</a><a href="#galaxy">Galaxy model</a><a href="#fit">Model vs data</a><a href="#lv">l–v diagram</a><a href="#beam">Beam &amp; Sun</a><a href="#rfi">Interference</a><a href="#gallery">Plot gallery</a><a href="#method">Method</a><a href="#caveats">Caveats</a></nav></div></nav>

<section class="band" id="notmeasured"><div class="wrap">
{as_html()}
</div></section>
{disc_html}
{arms3d_html}
{stack_html}
<section class="band" id="galaxy"><div class="wrap">
<h2>The neural Galaxy model: one sky, many Galaxies</h2>
<p>Small neural networks describe how fast the gas turns, how much there is, how thick its layer is, how it bends and where it gathers into arms. Fixed physics turns them into spectra as the telescope would see them. Each fit began from another starting point and went on until it settled.</p>
{src['fits_compared']}
<p class="cap"><b>These are not measurements.</b> Every line is a Galaxy that matches the recordings about equally well. Where the lines differ, the recordings do not decide. Do not take a value from these curves.</p>
<div class="scroll"><table><thead><tr><th>Fit</th><th>Start</th><th class="n">misfit</th><th class="n">on held-back pixels</th><th class="n">steps</th><th>settled</th><th>sound</th></tr></thead><tbody>{fit_rows}</tbody></table></div>
<p class="cap">Misfit: how far the model is from the recordings, on average over all channels (smaller is better). A fit is sound if its misfit stays the same when the finished model is looked at with a finer grid of directions that it was never fitted on.</p>
{held_html}
<h3>Adopted, not measured</h3>
<p>{e(FROM_ADOPTED)} Speed: {V0:.0f} ± {V0E:.0f} km/s. Mass inside the Sun's orbit: ({M0 / 1e11:.2f} ± {M0E / 1e11:.2f}) × 10<sup>11</sup> M<sub>⊙</sub>. One orbit: {AD['solar_orbit_Myr']:.0f} million years. Hydrogen velocities give only differences in angular speed: adding the same turn to the whole Galaxy changes no spectrum.</p>
</div></section>

<section class="band" id="fit"><div class="wrap">
<h2>How well the model reproduces your spectra</h2>
{src['model_vs_data']}
<p class="cap">Black: stacked LRO-H1 spectra. Red: the best-matching Galaxy model seen through the 14.7° beam. Median residual {val['median_rms_residual_K']:.1f} K against {val['median_noise_K']:.1f} K noise (reduced χ² ≈ {val['median_reduced_chi2']:.1f}). It matches {val['pixels_held_back']:,} pixels that were held back about as well (misfit {val['misfit_held_back']:.4f} against {val['misfit']:.4f}). {RULE} Remaining structure in the residual l–v map is real gas the smooth model does not include: local clouds, high-velocity clouds and individual arm segments.</p>
</div></section>

<section class="band" id="lv"><div class="wrap">
<h2>What the telescope sees directly</h2>
{src['lv_diagram']}
{src['classic_csc_terminal']}
<p class="cap">Left: integrated HI rises as csc|b| (fitted exponent {cl['W_vs_sinb_powerlaw_exponent']:.2f}; a pure slab gives 1), as it should for a flat layer around the Sun. The slab constant, tied to the standard local column of 3×10²⁰ cm⁻² per hemisphere, gives the intensity scale: effective Tsys ≈ {cl['Tsys_K_implied']:.0f} K from the raw data and {res['Tsys_from_model_K'][0]:.0f} K from the Galaxy models. Centre/right: raw terminal velocities, biased high by the beam. This is why the forward model is needed.</p>
</div></section>

<section class="band" id="beam"><div class="wrap">
<h2>The Sun calibrates the beam and finds a 10° pointing error</h2>
{src['sun_combined']}
<p class="cap">The 5–6 July 2024 El 60° scans drift straight through the Sun. A Gaussian fit to both transits gives a beam FWHM of {BEAM_FWHM:.1f}° (≈ a 1 m aperture; fitting each day separately gives {beam['fwhm']:.1f}° on average). With the nominal azimuth of 163° the Sun peaked 5.2° late. Requiring the HI plane crossings on all 12 southern tracks to fall at b = 0 independently gave an azimuth of 173°. With that correction the Sun passes the beam centre to within 0.03°. The off-axis panel shows a few-percent midday rise on days when the Sun is 18–27° away: that is sidelobe pickup and/or daytime gain drift. Frequency switching cancels it in the HI spectra.</p>
</div></section>

<section class="band" id="rfi"><div class="wrap">
<h2>Interference: a remarkably clean band</h2>
{src['rfi_report']}
<div class="two"><div>
<ul>
<li>A classical 6σ survey flags <b>{rfi['pixel_flag_percent']:.3f}%</b> of time–frequency pixels; <b>{rfi['broadband_flag_percent']:.0f}</b> broadband events; only {rfi['ant_positive_spikes']} antenna pixels above 6σ in {rfi['n_spectra']*256/1e6:.1f} million.</li>
<li>No persistent carrier. The busiest channel (1420.003 MHz) is barely above the noise background, mostly on 17 Sep 2024.</li>
<li>Short all-channel bursts on 7 Jun 2024, 05–06 UT (the worst day, {rfi['worst_files'][0][1]:.2f}% flagged).</li>
<li>Day vs night flag rate {rfi['dayhour_flag_percent']:.3f}% vs {rfi['nighthour_flag_percent']:.3f}%: no diurnal man-made pattern.</li>
<li>The receiver has its own spurs (±2 ppt, plus the DC point at band centre, plus a deep notch at 1419.26 MHz). They appear identically in Antenna and Reference, so Ant/Ref cancels them.</li>
</ul></div><div>
<h3>How it is removed (built into the pipeline)</h3>
<ol>
<li>Divide out sudden receiver gain jumps, then remove the sky with a 21-sample (~7 min) running median in time. The beam takes ~1 hour to cross a source, so only noise and RFI remain.</li>
<li>A neural network (a small U-Net, the <code>hi_rfi_clean</code> tool) looks at every time–frequency pixel of the Antenna and Reference streams separately. It was trained on real LRO-H1 scans with eight kinds of interference injected, and on held-out days it finds about 3× more RFI than a 6σ threshold for the same false-flag rate. Isolated spikes above 7σ are flagged too, and narrow steady features in the Antenna stream are left alone unless they last most of the file. Within the velocity range where Galactic hydrogen can appear, only strong (&gt;7σ) Antenna-stream flags are kept: bright hydrogen changes as the sky drifts through the beam and the network can mistake it for intermittent interference ({nnr['hi_window_flags_released'] if nnr else 0:,} such flags were released). Weaker RFI there is still removed by the clipping across days.</li>
<li>Grow flags ±1 channel. Blank flagged channels (no interpolation across them); drop spectra with more than 8% of channels flagged, and spectra whose baseline rms exceeds 1.5× the median.</li>
<li>Stack repeated days with a 4-MAD clipped mean per channel.</li>
</ol>
<p class="note">{nn_note}This keeps {gst['kept']:,} of {gst['total']:,} spectra. Robust and plain stacking give the same noise (2.11 vs 2.06 ×10⁻³ Tsys), confirming there is little RFI left to remove.</p>
</div></div>
</div></section>

<section class="band" id="method"><div class="wrap">
<h2>Method</h2>
<div class="two"><div>
<ol>
<li><b>Parse:</b> ezCol rows ending in "R" are reference spectra, frequency-switched to 1423.405 MHz. Values are RMS voltages, so power = value². The 10 Jan "Array" file is an exact duplicate and was dropped.</li>
<li><b>Pointing:</b> az 163 → 173° (Sun + HI geometry); RA/Dec → l, b; V<sub>LSR</sub> correction per sample.</li>
<li><b>Calibrate:</b> R = (Ant/Ref)². A per-file bandpass template from |b| &gt; 30° spectra, bridged across local-HI velocities. A per-spectrum baseline fitted only in kinematically line-free channels gives T/Tsys on a 2 km/s LSR grid.</li>
<li><b>Stack:</b> 1° RA bins per declination track, clipped mean over days, giving 4,593 sky pixels.</li>
</ol></div><div>
<ol start="5">
<li><b>Neural Galaxy:</b> PyTorch networks for V(R), Σ(R), h(R), the bend of the mid-plane z<sub>0</sub>(R,φ) and the arms m(x,y), plus the Sun's height, two line widths and the opacity scale. The beam is followed with a fine grid of directions (about 300 for a typical pixel, more close to the plane) and up to 140 steps along each, with T = A(1−e<sup>−τ</sup>). Every second pixel within 50° of the plane is fitted in every channel with a Huber loss.</li>
<li><b>Settling:</b> 2,400 steps of the Adam method, then an exact search (L-BFGS) until the misfit falls by less than 0.0001 in 1,000 steps. Last, the finished model is looked at with a finer, shifted grid. If its misfit differs by more than 0.001 the fit is not sound and is left out.</li>
<li><b>Distances</b> on the maps come from a flat rotation curve at {V0:.0f} km/s, not from the neural model.</li>
</ol></div></div>
</div></section>

<section class="band" id="gallery"><div class="wrap">
<h2>Plot gallery: {len(gal_index)} views of the data and the model</h2>
<p>Generated automatically by <code>step9_plots.py</code> every time the pipeline runs (<code>python run_all.py</code>).</p>
<details><summary>Jump to a figure</summary><div class="toc">{gallery_toc}</div></details>
{gallery_html}
</div></section>

<section class="band" id="caveats"><div class="wrap">
<h2>Caveats</h2>
<ul>
<li><b>{RULE}</b> See <a href="#notmeasured" style="color:var(--acc)">what is not measured</a>. Other kinds of model, for example with two gas layers, were not tried.</li>
<li>R<sub>0</sub> is fixed at 8.2 kpc. Every distance scales with it. Gas that streams lands at a wrong distance.</li>
<li>The tracks start at l ≈ 32° (R ≳ 4.4 kpc), so the inner Galaxy is not observed.</li>
<li>The 14.7° beam blurs latitude structure, so a thin and a thick layer look almost the same through it.</li>
<li>The absolute brightness scale comes from the standard local HI column (Dickey &amp; Lockman 1990), not from a hot/cold load. It carries about 25% systematic uncertainty.</li>
<li>LSR uses the classic 20 km/s solar motion. Non-circular streaming and high-velocity clouds are not modelled and show up in the residuals.</li>
<li>The northern az-17 tracks could not be pointing-checked (they never cross the plane), so they are used as recorded.</li>
<li><b>High-velocity clouds:</b> a dedicated search (−190 to −90 km/s, step4b_hvc.py) found {hvc_n} candidate pixel(s), all near the plane where Galactic emission reaches those velocities. There is no robust HVC detection at this sensitivity. An earlier version did report hundreds of HVC pixels, but they were 1–3 K baseline ramps caused by widening the baseline window, and the fix removed them.</li>
<li><b>Model limits:</b> the network is a smooth disc plus a gentle arm modulation, so the local gas near 0 km/s (Gould Belt, nearby clouds) dominates the remaining residuals.</li>
</ul>
<p class="cap">Report {VTAG} (pipeline {VREL}, made {VDATE}). Run everything with <code>python run_all.py</code> (or <code>--plots-only</code>). Pipeline: step1_parse → step0_beam/fig_sun → rfi_analysis → rfi_nn_mask (neural network) → step2_calibrate → step3_grid → step4_classic → step4b_hvc → step5_galaxy_nn (×{len(fits)}) → step6_results → step7_validate → step9_plots → step11_disc_diagram → step12_arms3d → step8_report.</p>
</div></section>
</body></html>"""
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
open(os.path.join(OUT, f"Milky_Way_HI_report_{VTAG}.html"), "w", encoding="utf-8").write(page)   # versioned copy (same img/ folder)
print("report written", len(page) // 1024, "KB")
