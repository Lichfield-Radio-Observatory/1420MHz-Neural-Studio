# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Save the reports and programs to the user's Documents folder, each with version and date (DDMMYY)
at the end of its name:

    Documents/Milky Way HI Neural Network/
        Reports/   Milky_Way_HI_report_V1.2_121226.docx, interactive 3D maps, disc map ...
        Programs/  Milky_Way_HI_pipeline_V1.2_121226.zip, and every versioned tool ZIP made in this
                   project (RFI cleaner, C++ port, Neural Studio ...)

Existing files are never overwritten: a file that already exists with different content gets a,b,c...
after the date. Usage: python save_release.py [destination folder]
"""
import filecmp, glob, os, shutil, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from version import VERSION_RELEASE, tag  # noqa: E402

DEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "Documents", "Milky Way HI Neural Network")


def put(src, folder, name):
    """Copy src to folder/name; if a different file of that name exists, add a, b, c ... to the name."""
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(name)
    out = os.path.join(folder, name)
    k = 0
    while os.path.exists(out) and not filecmp.cmp(src, out, shallow=False):
        out = os.path.join(folder, f"{stem}{chr(97 + k)}{ext}"); k += 1
    if not os.path.exists(out):
        shutil.copy2(src, out)
        print("saved", out)
    return out


def main():
    T = tag()
    rep, prog = os.path.join(DEST, "Reports"), os.path.join(DEST, "Programs")
    R = os.path.join(HERE, "report")
    # reports: the versioned report files, plus the stand-alone figures/maps renamed with the tag
    for f in glob.glob(os.path.join(R, f"Milky_Way_HI_report_{T}.docx")):
        put(f, rep, os.path.basename(f))
    extras = {os.path.join(R, "milky_way_arms_3d.html"): "Milky_Way_arms_3D",
              os.path.join(R, "milky_way_surface_3d.html"): "Milky_Way_HI_surface_3D",
              os.path.join(HERE, "figures", "milky_way_disc.png"): "Milky_Way_disc_map",
              os.path.join(HERE, "figures", "arms3d_views.png"): "Milky_Way_arms_3D_views"}
    for src, stem in extras.items():
        if os.path.exists(src):
            put(src, rep, f"{stem}_{T}{os.path.splitext(src)[1]}")
    # programs: the pipeline itself (code + the RFI network it uses, no data or caches)
    tmp = os.path.join(HERE, "logs", f"Milky_Way_HI_pipeline_{VERSION_RELEASE}.zip")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        top = f"Milky_Way_HI_pipeline_{VERSION_RELEASE}"
        for f in sorted(glob.glob(os.path.join(HERE, "*.py")) + [os.path.join(HERE, "README.md")]):
            z.write(f, f"{top}/{os.path.basename(f)}")
        for f in ("hi_rfi_clean.py", "rfi_unet_weights.npz", "README.md"):
            p = os.path.join(HERE, "hi_rfi_clean", f)
            if os.path.exists(p):
                z.write(p, f"{top}/hi_rfi_clean/{f}")
    put(tmp, prog, os.path.basename(tmp))
    # every other versioned program ZIP in the project (names like X_V1.2_121226.zip)
    for f in sorted(glob.glob(os.path.join(HERE, "*_V*_??????.zip")) + glob.glob(os.path.join(HERE, "release", "*_V*_??????.zip"))):
        if "results" not in os.path.basename(f).lower():          # result bundles are not programs
            put(f, prog, os.path.basename(f))
    print("release folder:", DEST)


if __name__ == "__main__":
    main()
