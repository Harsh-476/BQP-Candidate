"""Build a four-page main report with supporting appendices from saved outputs."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "BQP_Round_2_VQITE_Report.pdf"


def read_csv(name: str) -> list[dict]:
    with (ROOT / "results" / "data" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def setup_styles():
    regular = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf"
    bold = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf"
    italic = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Italic.ttf"
    pdfmetrics.registerFont(TTFont("Liberation", regular))
    pdfmetrics.registerFont(TTFont("Liberation-Bold", bold))
    pdfmetrics.registerFont(TTFont("Liberation-Italic", italic))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleX", parent=styles["Title"], fontName="Liberation-Bold",
                              fontSize=19, leading=22, alignment=TA_LEFT, spaceAfter=7))
    styles.add(ParagraphStyle(name="HeadingX", parent=styles["Heading2"], fontName="Liberation-Bold",
                              fontSize=12, leading=14, spaceBefore=4, spaceAfter=4))
    styles.add(ParagraphStyle(name="BodyX", parent=styles["BodyText"], fontName="Liberation",
                              fontSize=8.4, leading=11, spaceAfter=5))
    styles.add(ParagraphStyle(name="SmallX", parent=styles["BodyText"], fontName="Liberation",
                              fontSize=7.3, leading=9, spaceAfter=3))
    styles.add(ParagraphStyle(name="CaptionX", parent=styles["BodyText"], fontName="Liberation-Italic",
                              fontSize=7.2, leading=9, alignment=TA_CENTER, spaceAfter=3))
    styles.add(ParagraphStyle(name="AppendixX", parent=styles["Heading1"], fontName="Liberation-Bold",
                              fontSize=15, leading=18, spaceAfter=8))
    return styles


def p(text: str, style):
    return Paragraph(text, style)


def table(data, widths, font=7.2, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Liberation"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("LEADING", (0, 0), (-1, -1), font + 1.2),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#b9c1ca")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                     ("FONTNAME", (0, 0), (-1, 0), "Liberation-Bold")]
    t.setStyle(TableStyle(commands))
    return t


def image(path: str, width: float, height: float):
    return Image(str(ROOT / "results" / "figures" / path), width=width, height=height)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Liberation", 7)
    canvas.setFillColor(colors.HexColor("#586474"))
    canvas.drawString(0.55 * inch, 0.34 * inch, "BQP Round 2 | VQITE study")
    canvas.drawRightString(7.95 * inch, 0.34 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = setup_styles()
    body, small, heading = styles["BodyX"], styles["SmallX"], styles["HeadingX"]
    rows = read_csv("experiment_summary.csv")
    classical = read_csv("classical_validation.txt") if False else None
    vq = [r for r in rows if float(r["target_s"]) == 1.0]
    vq_short = [r for r in rows if float(r["target_s"]) == .1]
    vq_short_map = {(r["beta"], r["n_theta"], r["depth"]): r for r in vq_short}
    dt_rows = read_csv("timestep_diagnostics.csv")
    story = []

    # Main report page 1: classical baseline first, as required by the assignment.
    story += [p("Heat on a curved shell: VQITE study", styles["TitleX"]),
              p("BQP Round 2 | Classical baseline, variational limits, scaling, and tested alternative", body),
              p("1. Classical baseline", heading),
              p("The supplied cotangent finite-element package was preserved unchanged. The fixed source is x<sub>src</sub>=(4,0,0) for both beta values. At beta=0.2 the (theta,phi)=(0,0) vertex is (4.2,0,0), so its Gaussian value is 0.8007374. `check_package.py` passes all checks; recomputed reference values agree with the shipped CSV to 3.33e-16 maximum absolute difference.", body)]
    baseline = [["beta", "mesh", "s", "heat fraction", "norm retention"]]
    with (ROOT / "reference_values.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            baseline.append([row["beta"], f"{row['n_theta']}x{row['n_phi']}", row["s"],
                             f"{float(row['heat_fraction']):.8f}", f"{float(row['norm_retention']):.8f}"])
    story += [table(baseline, [0.6*inch, 0.75*inch, .45*inch, 1.25*inch, 1.25*inch], 7.4),
              Spacer(1, 6), p("The source is intentionally not moved with the deformed surface. The initial classical psi0 is unnormalized; the quantum statevector uses psi0/||psi0|| and retains ||psi0|| as a separate scale.", body), PageBreak()]

    # Main report page 2: method and trajectories.
    story += [p("2. Variational method", styles["AppendixX"]),
              p("For the normalized state, d|phi>/ds=-(S-<S>)|phi>. The McLachlan metric and force use the assignment definitions and A theta_dot=-C. Exact NumPy statevector simulation applies depth-1/2 Ry/Rz/RZZ layers to the amplitude-encoded initial vector. All gates are identity at zero parameters. State derivatives use the state-vector parameter-shift rule, the metric is solved by truncated SVD, and explicit Euler advances parameters.", body),
              p("The heat fraction is the real part of the required linear ratio sum_near sqrt(m_i)phi_i / sum_all sqrt(m_i)phi_i; the imaginary part is tracked. Norm retention is reconstructed by exp(-integral <S> ds), not from the normalized statevector norm. State comparisons remove global phase.", body),
              image("trajectory_heat.png", 7.0*inch, 2.88*inch),
              p("Heat fraction trajectories, 8x16 mesh. Depth-2 oscillations include excursions outside [0,1], exposing ansatz and metric instability.", styles["CaptionX"]),
              image("trajectory_norm.png", 7.0*inch, 2.88*inch),
              p("Norm retention from trapezoidal energy integration versus the matrix-exponential reference.", styles["CaptionX"]), PageBreak()]

    # Main report page 3: both beta values, meshes, depths and both target times.
    story += [p("3. Accuracy and scaling", styles["AppendixX"]),
              p("The assignment leaves exact mesh sizes, depths, time steps, accuracy thresholds, and cost units open. The experiments use beta=0 and 0.2; supplied meshes 8x16 and 16x32; depths 1 and 2; dt=0.05; and target times s=0.1 and 1.0.", body)]
    data = [["beta", "mesh", "depth", "parameters", "heat err.\ns=.1", "norm err.\ns=.1", "heat err.\ns=1", "norm err.\ns=1"]]
    for r in sorted(vq, key=lambda x: (float(x["beta"]), int(x["n_theta"]), int(x["depth"]))):
        r0 = vq_short_map[(r["beta"], r["n_theta"], r["depth"])]
        data.append([f"{float(r['beta']):.1f}", f"{r['n_theta']}x{r['n_phi']}", r["depth"], r["parameters"],
                     f"{float(r0['vqite_heat_abs_error']):.3f}", f"{float(r0['vqite_norm_abs_error']):.3f}",
                     f"{float(r['vqite_heat_abs_error']):.3f}", f"{float(r['vqite_norm_abs_error']):.3f}"])
    story += [table(data, [.42*inch, .62*inch, .38*inch, .62*inch, .86*inch, .86*inch, .86*inch, .86*inch], 6.3),
              Spacer(1, 8), image("error_vs_depth.png", 7.0*inch, 2.75*inch),
              p("Endpoint errors are non-monotonic with depth. The best combined s=1 case still has norm-retention error 0.206; maximum absolute errors are 0.315 (heat) and 0.279 (norm).", body), PageBreak()]

    # Main report page 4: alternative, timestep and claims.
    story += [p("4. Alternative and conclusion", styles["AppendixX"]),
              p("The tested alternative is implicit Euler, (I+dt S)psi_(k+1)=psi_k, solved by sparse direct linear solves. On beta=0, mesh 8x16, s=1, reducing dt from 0.1 to 0.0125 lowers heat error from 0.02119 to 0.00272 and norm error from 0.00778 to 0.00096. On beta=0.2 the corresponding errors fall from 0.02083/0.00878 to 0.00270/0.00108.", body)]
    ts = [["method", "beta", "dt", "heat abs. error", "norm abs. error", "runtime (s)"]]
    for method in ("implicit_euler", "vqite_depth1"):
        for r in dt_rows:
            if r["method"] == method and float(r["beta"]) == 0 and float(r["dt"]) in (.1, .0125, .05, .01):
                ts.append([method, f"{float(r['beta']):.1f}", r["dt"],
                           f"{float(r['heat_abs_error']):.4f}", f"{float(r['norm_abs_error']):.4f}",
                           f"{float(r['runtime_seconds']):.3f}"])
    story += [table(ts, [1.25*inch, .5*inch, .55*inch, 1.15*inch, 1.15*inch, .8*inch], 7),
              Spacer(1, 7), p("For VQITE depth 1 on beta=0, the s=1 heat error only changes from 0.07899 at dt=0.05 to 0.07506 at dt=0.01; norm error remains about 0.14865. This indicates dominant ansatz/variational error, not time-discretization error. The maximum raw metric condition number is 2.79e34, and the maximum absolute imaginary component of the heat ratio over saved trajectories is 0.398.", body),
              image("alternative_comparison.png", 6.95*inch, 2.78*inch),
              p("The implicit-Euler alternative is much more accurate on these small cases and ran substantially faster in this CPU statevector comparison. No quantum advantage is demonstrated. Exact statevector simulation scales exponentially, and physical amplitude-state preparation, measurements, and hardware noise are excluded.", body), PageBreak()]

    # Supporting appendix pages.
    story += [p("Appendix A. Mesh, parameter and runtime scaling", styles["AppendixX"]),
              image("error_vs_mesh.png", 6.95*inch, 2.78*inch),
              image("parameters_vs_qubits.png", 3.3*inch, 2.45*inch),
              image("runtime_vs_mesh.png", 3.3*inch, 2.45*inch),
              p("For 7 and 9 qubits, the implemented parameter counts are 21/42 and 27/54 at depths 1/2. Exact-statevector runtimes include circuit evaluations and dense state operations but omit state preparation and measurements.", body), PageBreak(),
              p("Appendix B. Numerical diagnostics", styles["AppendixX"]),
              image("metric_diagnostics.png", 6.95*inch, 2.78*inch),
              image("beta_comparison.png", 6.95*inch, 2.78*inch),
              p("S was symmetric to relative errors below 6.1e-17. The null-vector residual ||S sqrt(m)||/||sqrt(m)|| was below 2.9e-15. The smallest four algebraic eigenvalues contained the expected single zero mode and no materially negative eigenvalue. The beta=0 mesh-area errors against 4 pi^2 R are -4.103% (8x16), -1.040% (16x32), and -0.261% (32x64). The latter two meet the supplied checker tolerances.", body),
              p("Reproduction: `.venv/bin/python scripts/reproduce_all.py`. The full row-wise CSV comparison and checks are in `results/data/classical_validation.txt`; all trajectory data and solver diagnostics are saved in `results/data/`.", small)]

    doc = SimpleDocTemplate(str(OUT), pagesize=letter, rightMargin=.55*inch,
                            leftMargin=.55*inch, topMargin=.5*inch, bottomMargin=.58*inch,
                            title="BQP Round 2 VQITE Report", author="BQP Candidate")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUT)


if __name__ == "__main__":
    build()
