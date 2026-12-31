# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.6_301226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""What this analysis does NOT measure, and why.  Used by the results file, the figures, the report and the Studio.

A good match is not a measurement: very different Galaxies give nearly the same spectra through a wide beam.
Print the table with: python not_measured.py
"""
RULE = "A good match is not a measurement."

NOTICE = ("The Galaxy model matches the spectra well, but very different Galaxies match them about equally well. "
          "The quantities below are therefore not measured, and no values are given for them.")

WHY_OLD = ("Versions up to V1.3 did give values for them. Those values are withdrawn. The telescope's beam was followed "
           "with only 13 directions, about 8 degrees apart, wider than the distant gas layer looks from here, and each "
           "fit was stopped after a set number of steps, before it had settled.")

NOT_MEASURED = [
    ("Thickness of the hydrogen layer, and whether it grows outwards",
     "The beam is many times wider than the layer looks at most distances, so thin and thick layers give nearly the "
     "same spectra."),
    ("Rotation curve outside the Sun's orbit",
     "Hydrogen gives a speed along the line of sight, not a distance. A rising curve with one layout "
     "of the gas gives nearly the same spectra as a falling curve with another. Independent distances are needed, for example from masers or stars."),
    ("Oort's constants A and B",
     "They are the slope of the rotation curve at the Sun, where the unmeasured outer curve joins the inner one."),
    ("Mass beyond the Sun's orbit, and how much of it is dark",
     "It follows from the outer rotation curve."),
    ("Warp of the disc, and the Sun's height above it",
     "The shifts in latitude are small beside the beam, and other parts of the model can make up for them."),
    ("Density of matter in the mid-plane",
     "It follows from the thickness of the layer."),
    ("How the gas thins outwards, and its total mass",
     "Both need the distances that only the rotation curve gives. The amount of gas near the Sun is a published value "
     "that sets the brightness scale."),
]

FROM_ADOPTED = ("The speed of the Sun's orbit is adopted from the motion of Sgr A* (Reid & Brunthaler 2020). It is not "
                "measured here. The mass inside the Sun's orbit follows from it.")


def as_text(width=100):
    import textwrap
    w = lambda s, ind="": textwrap.fill(s, width, initial_indent=ind, subsequent_indent=ind)
    out = ["NOT MEASURED. " + RULE, "", w(NOTICE), ""]
    for what, why in NOT_MEASURED:
        out += [w("- " + what), w(why, "    ")]
    return "\n".join(out + ["", w(WHY_OLD)])


def as_html(head="h2"):
    from html import escape as e
    rows = "".join(f"<tr><td><b>{e(a)}</b></td><td>{e(b)}</td></tr>" for a, b in NOT_MEASURED)
    return (f'<{head}>What is not measured</{head}><p><b>{e(RULE)}</b> {e(NOTICE)}</p>'
            f'<div class="scroll"><table><thead><tr><th>Not measured</th><th>Why not</th></tr></thead><tbody>{rows}</tbody>'
            f'</table></div><p>{e(WHY_OLD)}</p>')


if __name__ == "__main__":
    print(as_text())
