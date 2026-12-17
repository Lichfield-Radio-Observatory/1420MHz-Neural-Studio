# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.3_171226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 8: build the HTML report (report/index.html) from the computed JSON results and figures."""
import os, json, html, shutil
import numpy as np
from galaxy_model import BEAM_FWHM

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "cache"); FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "report")
shutil.rmtree(os.path.join(OUT, "img"), ignore_errors=True); os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(C, n)))
laws, cl, rfi, val, beam = J("laws.json"), J("classic.json"), J("rfi_stats.json"), J("validation.json"), J("beam.json")
from version import tag as _vtag, VERSION_RELEASE as VREL, today as _vtoday
VTAG = _vtag(); VDATE = f"{_vtoday()[:2]}/{_vtoday()[2:4]}/20{_vtoday()[4:]}"
import numpy as _np
DECS = sorted(set(_np.round(_np.load(os.path.join(HERE, "cache", "pix.npz"))["dec"], 2)))
nnr = J("rfi_nn_stats.json") if os.path.exists(os.path.join(HERE, "cache", "rfi_nn_stats.json")) else None
gst = J("grid_stats.json") if os.path.exists(os.path.join(HERE, "cache", "grid_stats.json")) else dict(kept=53443, total=53509)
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


def pm(pair, fmt="{:.1f}", scale=1.0):
    v, s = pair
    if s is None:
        return fmt.format(v * scale)
    return f"{fmt.format(v * scale)} ± {fmt.format(s * scale)}"


rc = laws["rotation_curve_laws"]; best = rc[0]
flat = next(d for d in rc if d["name"] == "flat")
plaw = next(d for d in rc if d["name"] == "power law")
lin = next(d for d in rc if d["name"] == "linear")
sd = laws["surface_density_laws"][0]; fl = laws["flaring_laws"][0]; rh = laws["rho0_laws"][0]
mm = laws["mass_model"]; wl = laws["warp_law"]
Rlo, Rhi = laws["R_supported"]
sp = laws.get("spiral_ridge")


def law_row(title, law, meaning, ok=True):
    return f"<tr><td>{e(title)}</td><td class='eq'>{law}</td><td>{meaning}</td></tr>"


def fmtp(d, i, f="{:.2f}"):
    return f.format(d["params"][i]) + (" ± " + f.format(d["perr"][i]) if d["perr"][i] > 0 else "")


# ---- headline built from the results, not assumed
dvdr = laws["dVdR_R0"][0]
shape = "a nearly flat" if abs(dvdr) < 4 else ("a rising" if dvdr > 0 else "a falling")
dmf = laws["DM_fraction_within_Rmax"]
flare_ok = fl["name"] != "constant"
A_lit, A_lit_err = 15.3, 0.4
A_tension = abs(laws["Oort_A"][0] - A_lit) / max(np.hypot(laws["Oort_A"][1], A_lit_err), 0.5)
G_kpc = 4.30091e-6
M_flat = laws["V0_adopted"][0] ** 2 * laws["R_max_supported"] / G_kpc
if A_tension > 3:
    headline = ("A neural network reads 53,000 Ptarmigan Array hydrogen spectra and maps a flaring, warped HI disc "
                "around a Galaxy whose mass is mostly unseen. The 15° beam leaves the slope of the rotation curve uncertain.")
else:
    headline = (f"A neural network reads 53,000 Ptarmigan Array hydrogen spectra and finds {shape} rotation curve, "
                f"{dmf*100:.0f}% unseen mass inside {laws['R_max_supported']:.0f} kpc"
                + (", and an HI disc that flares outward" if flare_ok else ""))
A_note = (f"Oort A = {laws['Oort_A'][0]:.1f} ± {laws['Oort_A'][1]:.1f} is gauge-free (measured directly by HI). "
          f"The accepted value is ≈{A_lit} (Bovy 2017); " +
          ("agreement within 2σ." if abs(laws['Oort_A'][0] - A_lit) < 2 * max(laws['Oort_A'][1], 1) else
           "the difference comes from an outer-disc degeneracy that HI alone cannot break (see caveats and figure 27)."))
_hv = os.path.join(HERE, "cache", "hvc.json")
hvc_n = json.load(open(_hv)).get("n_hvc_pixels", "few") if os.path.exists(_hv) else "few"
rows = []
rows.append(law_row("Rotation", f"V(R) = V<sub>0</sub> (R/R<sub>0</sub>)<sup>α</sup>, &nbsp;V<sub>0</sub> = {fmtp(plaw,0,'{:.0f}')} km/s, α = {fmtp(plaw,1)}",
                    f"{'Near-flat' if abs(plaw['params'][1]) < 0.1 else ('Rising' if plaw['params'][1] > 0 else 'Falling')} rotation from {Rlo:.1f} to {Rhi:.1f} kpc (but see the Oort-A caveat on the slope); symbolic regression ranks <b>{e(best['name'])}</b> first (BIC). Keplerian decline rejected by ΔBIC = {next(d for d in rc if d['name']=='Keplerian')['bic']-best['bic']:.0f}."))
rows.append(law_row("Mass", f"M(&lt;R) = V²R/G: &nbsp;M(&lt;R<sub>0</sub>) = {laws['M_enc_R0'][0]/1e10:.1f} ± {laws['M_enc_R0'][1]/1e10:.1f} ×10<sup>10</sup> M<sub>⊙</sub>; M(&lt;{laws['R_max_supported']:.0f} kpc) = {laws['M_enc_Rmax'][0]/1e10:.1f} ± {laws['M_enc_Rmax'][1]/1e10:.1f} ×10<sup>10</sup> M<sub>⊙</sub>",
                    f"Enclosed mass keeps rising while the HI and stars thin out: about {laws['DM_fraction_within_Rmax']*100:.0f}% of the mass inside {laws['R_max_supported']:.0f} kpc is unseen (dark) in the bulge+disc+NFW fit. Treat the outer masses as upper limits; a flat curve gives ≈{M_flat/1e10:.0f}×10<sup>10</sup> M<sub>⊙</sub>, still mostly dark."))
rows.append(law_row("Oort constants", f"A = {pm(laws['Oort_A'])} , &nbsp;B = {pm(laws['Oort_B'])} km s<sup>-1</sup> kpc<sup>-1</sup>",
                    f"{A_note} B depends on the adopted Ω<sub>0</sub>. Solar orbit ≈ {laws['solar_orbit_period_Myr']:.0f} Myr."))
rows.append(law_row("HI surface density", f"Σ<sub>HI</sub> ∝ exp(−(R−R<sub>0</sub>)/R<sub>s</sub>), &nbsp;R<sub>s</sub> = {fmtp(sd,1 if sd['k']>1 else 0)} kpc" if sd["name"] == "exponential" else e(sd["latex"]) + " " + str(np.round(sd["params"], 2).tolist()),
                    f"Best of {len(laws['surface_density_laws'])} candidate forms ({e(sd['name'])}). Local Σ<sub>HI</sub> ≈ {laws['Sigma_HI_R0_Msun_pc2']:.1f} M<sub>⊙</sub>/pc²; atomic gas mass inside {Rhi:.0f} kpc ≈ {laws['M_atomic_gas_within_Rmax_incl_He'][0]/1e9:.1f} ×10<sup>9</sup> M<sub>⊙</sub> (incl. He)."))
rows.append(law_row("Flaring", f"h(R) = h<sub>0</sub> exp((R−R<sub>0</sub>)/R<sub>f</sub>), &nbsp;R<sub>f</sub> = {fmtp(fl,1)} kpc" if fl["name"] == "exponential flare" else e(fl["latex"]) + " " + str(np.round(fl["params"], 3).tolist()),
                    f"The HI layer thickens outward ({e(fl['name'])} preferred). Half-thickness (HWHM) at the Sun ≈ {laws['HWHM_R0_pc']:.0f} pc."))
rows.append(law_row("Vertical gravity", f"ρ<sub>0</sub>(R) = σ²/(4πG h<sub>g</sub>²): &nbsp;ρ<sub>0</sub>(R<sub>0</sub>) = {laws['rho0_dyn_R0_Msun_pc3'][0]:.3f} ± {laws['rho0_dyn_R0_Msun_pc3'][1]:.3f} M<sub>⊙</sub>/pc³, scale length {rh['params'][1]:.1f} kpc",
                    f"Gas pressure (σ<sub>eff</sub> = {pm(laws['sigma_eff_kms'])} km/s) balanced against disc gravity gives the local mid-plane density. That is about 4× below the Oort limit of ~0.1 M<sub>⊙</sub>/pc³, because magnetic fields and cosmic rays also hold the gas up, so this is a lower bound."))
rows.append(law_row("Warp", f"z<sub>0</sub> = a (R−R<sub>w</sub>)² sin(φ−φ<sub>n</sub>), &nbsp;R<sub>w</sub> = {wl['R_w']:.1f} kpc, φ<sub>n</sub> = {wl['phi_node_deg']:.0f}°",
                    f"Mid-plane displaced by up to {wl['z_at_15kpc_max_pc']:.0f} pc at 15 kpc and {wl['z_at_Rmax_max_pc']:.0f} pc at {Rhi:.0f} kpc (rms of law fit {wl['rms_fit_pc']:.0f} pc)."))
rows.append(law_row("Sun's height", f"z<sub>⊙</sub> = {pm(laws['z_sun_pc'], '{:.0f}')} pc", "Consistent with zero within the bootstrap spread; independent stellar estimates put the Sun 15–25 pc north. A 15° beam cannot resolve offsets this small."))
if sp:
    rows.append(law_row("Spiral arm", f"ln R = c − φ tan ψ, &nbsp;ψ ≈ {sp['pitch_deg']:.0f}°", f"Ridge of excess HI traced over {len(sp['points'])} azimuth steps in the outer Galaxy (Perseus/Outer arm region). Tentative."))

GAL = os.path.join(FIG, "gallery")
gal_index = json.load(open(os.path.join(GAL, "index.json"), encoding="utf-8")) if os.path.exists(os.path.join(GAL, "index.json")) else []
gallery_html = "".join(
    f'<article class="gi" id="g{i + 1}"><h3>{i + 1}. {e(g["title"])}</h3>{img(os.path.join(GAL, g["file"]), g["title"])}<p class="cap">{e(g["caption"])}</p></article>'
    for i, g in enumerate(gal_index))
gallery_toc = "".join(f'<a href="#g{i + 1}">{i + 1}. {e(g["title"])}</a>' for i, g in enumerate(gal_index))
src = {}
for k in ["sun_combined", "rfi_report", "lv_diagram", "classic_csc_terminal", "galaxy_laws", "model_vs_data"]:
    src[k] = img(k + ".png", k.replace("_", " "))

disc_html = ""
if os.path.exists(os.path.join(HERE, "figures", "milky_way_disc.png")):
    arms = J("arms.json") if os.path.exists(os.path.join(C, "arms.json")) else {}
    oa = arms.get("outer_arm", {}); pa = arms.get("perseus", {}); sl = arms.get("sagittarius_tangent_l", [52, 56])
    import statistics as _st
    disc_html = f"""<section class="band" id="disc"><div class="wrap">
<h2>Map of the disc: the arms in your data, with the numbers</h2>
{img(os.path.join(HERE, "figures", "milky_way_disc.png"), "annotated face-on map of the Milky Way disc")}
<p class="cap">The disc viewed from the north Galactic pole, with every headline value from this report. The arms are drawn only where your spectra show an emission ridge near b = 0, placed with kinematic distances from a flat rotation curve at 236 km/s.
<b>Outer arm</b>: a continuous ridge from l = {oa.get('l', [36])[0]:.0f}° to {oa.get('l', [86])[-1]:.0f}° at {oa.get('v', [-44])[0]:.0f} to {oa.get('v', [-74])[-1]:.0f} km/s, i.e. gas on the far side of the first quadrant at R ≈ {_st.median(oa.get('R_flat', [12])):.0f} kpc.
<b>Perseus arm</b>: a ridge at ≈ −52 km/s for l = {pa.get('l', [118])[0]:.0f}–{pa.get('l', [128])[-1]:.0f}°, kinematic distance ≈ {_st.median(pa.get('d_flat', [4.3])):.1f} kpc (parallaxes give ≈2 kpc; the arm's streaming motion is well known to inflate kinematic distances).
<b>Sagittarius arm</b>: extra gas at the terminal velocity for l ≈ {sl[0]:.0f}–{sl[1]:.0f}°, the arm's tangent.
<b>Local arm</b>: the bright gas near 0 km/s in all directions.
With the network's own rising curve the same ridges would land implausibly far out (Outer arm at R ≈ {_st.median(oa.get('R_net', [22])):.0f} kpc), which is further evidence for the flat curve.</p>
{img(os.path.join(HERE, "figures", "arm_ridges_lv.png"), "emission ridges in the longitude-velocity diagram") if os.path.exists(os.path.join(HERE, "figures", "arm_ridges_lv.png")) else ""}
<p class="cap">Where the arms come from. Left: your plane spectra as a longitude–velocity diagram, with the ridges picked out automatically. Right: what remains after subtracting the smooth neural model; red is gas the model lacks. The Sagittarius excess sits just under the terminal velocity at l ≈ 52–56°.
The Galactic bar, the Scutum–Centaurus and Norma arms lie at l &lt; 32°, below your southern limit, so they are not in this data; the bar is outlined from the literature for orientation only.</p>
</div></section>
"""

arms3d_html = ""
if os.path.exists(os.path.join(HERE, "figures", "arms3d_oblique.png")) and os.path.exists(os.path.join(C, "arms3d.json")):
    a3 = J("arms3d.json")["summary"]
    so, sp_, ss = a3.get("outer_arm", {}), a3.get("perseus", {}), a3.get("sagittarius", {})
    f3 = lambda n: img(os.path.join(HERE, "figures", n), n.replace("_", " ").replace(".png", ""))
    arms3d_html = f"""<section class="band" id="arms3d"><div class="wrap">
<h2>The arms in 3D</h2>
<p>Each arm's gas was placed in three dimensions: its velocity gives the distance (flat rotation curve), and its latitude gives the height above the plane. Fitting how the arm's emission changes across the drift tracks' latitudes measures where the arm sits vertically. Heights are exaggerated ×5 in the pictures.
An <a href="milky_way_arms_3d.html">interactive 3D version</a> (rotate and zoom in any browser) is saved as <code>figures/milky_way_arms_3d.html</code>.</p>
{f3("arms3d_oblique.png")}
<p class="cap">Your hydrogen gas in 3D. Coloured dots are the gas that belongs to each arm; thick tubes are the arm centres at their measured heights, with thin lines at ± the HI layer's half-thickness. The blue sheet is the neural model's warped mid-plane.</p>
{f3("arms3d_views.png")}
<p class="cap">The same scene from above, from two edge-on directions and from beyond the outer disc.</p>
{f3("arms3d_gas_layer.png")}
<p class="cap">The neural model's HI layer in 3D: the warped mid-plane, the flaring thickness (wire mesh), and the measured arm heights as stalks.</p>
{f3("arms3d_heights.png")}
<p class="cap">How the heights are measured. <b>Outer arm</b>: mean z = {so.get('z_mean_pc', 0):+.0f} pc ({so.get('n_good', 0)} of {so.get('n_all', 0)} longitudes usable). It lies north of the plane, the same direction as the model's warp there ({so.get('model_midplane_z_pc', 0):+.0f} pc), and rises to over 1 kpc at its far end (l ≈ 36°, 17 kpc away, where 1° of latitude is 300 pc). <b>Perseus arm</b>: brighter south of the plane (mean z ≈ {sp_.get('z_mean_pc', 0):+.0f} pc). Your tracks reach only |b| ≥ 5.6° there, so the direction is reliable but not the size. <b>Sagittarius arm</b>: z ≈ {ss.get('z_mean_pc', 0):+.0f} pc at its tangent (one usable longitude). No arm's thickness is resolved: each is thinner than the 14.7° beam can measure.</p>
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

rc_table = "".join(f"<tr><td>{e(d['name'])}</td><td class='n'>{d['k']}</td><td class='n'>{d['bic']-best['bic']:.1f}</td><td>{e(', '.join(f'{x:.3g}' for x in d['params']))}</td></tr>" for d in rc)

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ptarmigan Galaxy laws {VTAG}</title>
<meta name="claude:search" content="A research write-up that analyses hydrogen-line drift scans from a small radio telescope with a physics-informed neural network. It derives the Milky Way rotation curve, enclosed mass, HI disc flaring, warp and spiral structure, and documents the beam, pointing and interference checks. Dark observatory-style page with figure plates and a table of discovered laws, like a journal paper or observing report.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@500;800&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a research write-up for a radio-astronomy society
   IDEA an observatory report: night ground, findings first, figures as white printed plates
   PICTURE the neural rotation-curve/mass/structure plate, then supporting plates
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
<p class="lede">LRO-H1 drift scans from January to November 2024 ({len(DECS)} declination tracks, Dec {DECS[0]:+.1f}° to {DECS[-1]:+.1f}°) were calibrated, checked for interference, and fitted by a physics-informed neural Galaxy model that is ray-traced through the telescope's own 14.7° beam. Symbolic regression then turned each learned field into an explicit law.</p>
<div class="figs">
<div><b>{laws['V0'][0]:.0f} km/s</b><span>circular speed at the Sun (adopted from Sgr A*, ± {laws['V0_adopted'][1]:.0f})</span></div>
<div><b>{M_flat/1e10:.0f}–{laws['M_enc_Rmax'][0]/1e10:.0f}×10¹⁰ M⊙</b><span>mass inside {laws['R_max_supported']:.0f} kpc (flat curve – network curve)</span></div>
<div><b>{(1-0.6e11/M_flat)*100:.0f}–{laws['DM_fraction_within_Rmax']*100:.0f}%</b><span>unseen fraction inside {laws['R_max_supported']:.0f} kpc</span></div>
<div><b>{laws['HWHM_R0_pc']:.0f} pc</b><span>HI half-thickness at the Sun</span></div>
<div><b>R² = {val['R2']:.2f}</b><span>spectral variance explained by the model</span></div>
</div></div></header>
<nav class="band" style="padding-block:0 8px"><div class="wrap"><nav><a href="#disc">Disc map</a><a href="#arms3d">3D arms</a><a href="#stacked">Stacked spectra</a><a href="#laws">Laws</a><a href="#galaxy">Galaxy model</a><a href="#fit">Model vs data</a><a href="#lv">l–v diagram</a><a href="#beam">Beam &amp; Sun</a><a href="#rfi">Interference</a><a href="#gallery">Plot gallery</a><a href="#method">Method</a><a href="#caveats">Caveats</a></nav></div></nav>

{disc_html}
{arms3d_html}
{stack_html}
<section class="band" id="laws"><div class="wrap">
<h2>The laws the data support</h2>
<p>Each row is the best-ranked closed form (lowest BIC) for a field learned by the network, valid over the radii your data actually constrain: {Rlo:.1f}–{Rhi:.1f} kpc, with R<sub>0</sub> = 8.2 kpc assumed. Uncertainties are the spread of four bootstrap fits.</p>
<p class="note">HI velocities measure only the <i>difference</i> of angular velocities, Ω(R) − Ω<sub>0</sub>: adding solid-body rotation changes no spectrum. The absolute speed is therefore set from the Sgr A* proper motion (V<sub>0</sub> = {laws['V0_adopted'][0]:.0f} ± {laws['V0_adopted'][1]:.0f} km/s). With HI alone, a perfectly flat curve would require V<sub>0</sub> ≈ {laws['V0_if_flat']:.0f} km/s.</p>
<div class="scroll"><table><thead><tr><th>Quantity</th><th>Law found</th><th>What it means</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</div></section>

<section class="band" id="galaxy"><div class="wrap">
<h2>The neural Galaxy: rotation, mass, gas, thickness and shape</h2>
{src['galaxy_laws']}
<p class="cap">Top: rotation curve (grey lines = bootstrap fits, black dots = raw tangent points, which sit too high because the wide beam drags in lower-longitude gas), enclosed mass, HI surface density. Bottom: HI half-thickness (flaring), dynamical mid-plane density from vertical equilibrium, and the face-on map of non-axisymmetric HI (red = more gas than an axisymmetric disc) with warp contours. Grey bands mark radii the data do not constrain.</p>
<div class="two"><div>
<h2>Which rotation law wins?</h2>
<div class="scroll"><table><thead><tr><th>Candidate</th><th class="n">constants</th><th class="n">ΔBIC</th><th>fitted values</th></tr></thead><tbody>{rc_table}</tbody></table></div>
</div><div>
<h2>Is there dark matter?</h2>
<p>With the bulge fixed at {mm['bulge_fixed'][0]/1e10:.1f}×10¹⁰ M⊙ and a stellar disc of scale length {mm['disc_scale_length_fixed']} kpc, <b>baryons alone</b> give χ² = {mm['baryons_only']['chi2']:.0f} (disc mass {mm['baryons_only']['Mdisc']/1e10:.1f}×10¹⁰ M⊙). Adding an <b>NFW dark halo</b> gives χ² = {mm['baryons_plus_NFW']['chi2']:.0f} (disc {mm['baryons_plus_NFW']['Mdisc']/1e10:.1f}×10¹⁰ M⊙, halo scale radius {mm['baryons_plus_NFW']['rs']:.0f} kpc).</p>
<p>The atomic gas the telescope sees totals only about {laws['M_atomic_gas_within_Rmax_incl_He'][0]/1e9:.0f}×10⁹ M⊙, around {laws['M_atomic_gas_within_Rmax_incl_He'][0]/laws['M_enc_Rmax'][0]*100:.0f}% of the dynamical mass.</p>
</div></div>
</div></section>

<section class="band" id="fit"><div class="wrap">
<h2>How well the model reproduces your spectra</h2>
{src['model_vs_data']}
<p class="cap">Black: stacked LRO-H1 spectra. Red: the neural Galaxy seen through the 14.7° beam. Median residual {val['median_rms_residual_K']:.1f} K against {val['median_noise_K']:.1f} K noise (reduced χ² ≈ {val['median_reduced_chi2']:.1f}). Remaining structure in the residual l–v map is real gas the smooth model does not include: local clouds, high-velocity clouds and individual arm segments.</p>
</div></section>

<section class="band" id="lv"><div class="wrap">
<h2>What the telescope sees directly</h2>
{src['lv_diagram']}
{src['classic_csc_terminal']}
<p class="cap">Left: integrated HI rises as csc|b| (fitted exponent {cl['W_vs_sinb_powerlaw_exponent']:.2f}; a pure slab gives 1), the signature of a thin plane-parallel layer around the Sun. The slab constant, tied to the standard local column of 3×10²⁰ cm⁻² per hemisphere, gives the intensity scale: effective Tsys ≈ {cl['Tsys_K_implied']:.0f} K from the raw data and {laws['Tsys_from_model_K'][0]:.0f} K from the beam-corrected model. Centre/right: raw terminal velocities, biased high by the beam. This is why the forward model is needed.</p>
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
<li><b>Neural Galaxy:</b> PyTorch MLP fields for V(R), Σ(R), h(R), warp z<sub>0</sub>(R,φ) and arm modulation m(x,y), plus z<sub>⊙</sub>, two line widths and the opacity scale. Each pixel is ray-traced through 21 beam samples × 140 line-of-sight steps, with T = A(1−e<sup>−τ</sup>), and fitted to every channel with a Huber loss. Four bootstrap runs of 3,000 steps each.</li>
<li><b>Laws:</b> each field is fitted against a library of closed forms and ranked by BIC, then turned into physics: M = V²R/G, Oort A and B, flaring, and the isothermal-layer density ρ<sub>0</sub> = σ²/(4πG h<sub>g</sub>²).</li>
</ol></div></div>
</div></section>

<section class="band" id="gallery"><div class="wrap">
<h2>Plot gallery: {len(gal_index)} views of the data, the model and the relationships it found</h2>
<p>Generated automatically by <code>step9_plots.py</code> every time the pipeline runs (<code>python run_all.py</code>). Groups: data and instrument (1–9), rotation and kinematics (10–12), mass (13–14), gas-disc structure (15–20), physical relationships (21–22), model quality and robustness (23–26), rotation-curve tests (27).</p>
<details><summary>Jump to a figure</summary><div class="toc">{gallery_toc}</div></details>
{gallery_html}
</div></section>

<section class="band" id="caveats"><div class="wrap">
<h2>Caveats</h2>
<ul>
<li><b>Rotation-curve slope (investigated, gallery figure 27):</b> the network's curve dips to a minimum at the Sun and rises beyond it ({laws['dVdR_R0'][0]:+.0f} ± {laws['dVdR_R0'][1]:.0f} km s<sup>-1</sup> kpc<sup>-1</sup>), giving Oort A = {laws['Oort_A'][0]:.1f} ± {laws['Oort_A'][1]:.1f} against the accepted {A_lit} ± {A_lit_err}. Refits with the curve held fixed show:
<ul><li>Inside the solar circle, a flat curve fits the terminal velocities as well as the network's own curve, and a curve rising through R<sub>0</sub> is strongly rejected.</li>
<li>The rise is driven by gas beyond the solar circle, mostly the far side of the first quadrant at −140 to −40 km/s.</li>
<li>Allowing a lopsided outer disc removes more than half of the flat curve's deficit.</li>
<li>Fitting the Sun's own motion changes nothing: the correction is under 2 km/s, so the LSR velocities are sound. The calibration baseline window was also checked.</li></ul>
This is the known degeneracy of HI-only outer rotation curves: without independent distances, a rising curve and a lopsided or elliptical outer disc produce the same spectra through a 15° beam. Oort A inherits it because the smooth curve has to join the two sides at R<sub>0</sub>. Treat the outer rise, and the masses at R &gt; 12 kpc that follow from it, as upper limits. With a flat curve at the adopted V<sub>0</sub>, the mass inside {laws['R_max_supported']:.0f} kpc would be ≈ {M_flat/1e11:.1f} × 10<sup>11</sup> M⊙ instead of {laws['M_enc_Rmax'][0]/1e11:.1f} × 10<sup>11</sup> M⊙. Even then most of it is unseen, because the stars and gas supply only ~0.6 × 10<sup>11</sup> M⊙.</li>
<li>R<sub>0</sub> is fixed at 8.2 kpc. Kinematic distances, and therefore every radius and mass, scale with it.</li>
<li>Tangent points start at l ≈ 32° (R ≳ 4.4 kpc). Inside that, the curve is the network's extrapolation; the bulge mass is taken from the literature.</li>
<li>The 14.7° beam blurs latitude structure. Thickness and warp come from the forward model, so they depend on the sech² layer shape assumed.</li>
<li>The absolute brightness scale comes from the standard local HI column (Dickey &amp; Lockman 1990), not from a hot/cold load. HI masses carry about 25% systematic uncertainty.</li>
<li>LSR uses the classic 20 km/s solar motion. Non-circular streaming and high-velocity clouds are not modelled and show up in the residuals.</li>
<li>The northern az-17 tracks could not be pointing-checked (they never cross the plane), so they are used as recorded.</li>
<li><b>High-velocity clouds:</b> a dedicated search (−190 to −90 km/s, step4b_hvc.py) found {hvc_n} candidate pixel(s), all near the plane where Galactic emission reaches those velocities. There is no robust HVC detection at this sensitivity. An earlier version did report hundreds of HVC pixels, but they were 1–3 K baseline ramps caused by widening the baseline window, and the fix removed them.</li>
<li><b>Model limits:</b> the network is a smooth disc plus a gentle arm modulation, so the local gas near 0 km/s (Gould Belt, nearby clouds) dominates the remaining residuals (gallery figure 24).</li>
</ul>
<p class="cap">Report {VTAG} (pipeline {VREL}, made {VDATE}). Run everything with <code>python run_all.py</code> (or <code>--plots-only</code>). Pipeline: step1_parse → step0_beam/fig_sun → rfi_analysis → rfi_nn_mask (neural network) → step2_calibrate → step3_grid → step4_classic → step4b_hvc → step5_galaxy_nn (×4) → step6_laws → step7_validate → step9_plots → step8_report.</p>
</div></section>
</body></html>"""
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
open(os.path.join(OUT, f"Milky_Way_HI_report_{VTAG}.html"), "w", encoding="utf-8").write(page)   # versioned copy (same img/ folder)
print("report written", len(page) // 1024, "KB")
