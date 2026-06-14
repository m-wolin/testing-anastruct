"""
Cantilever beam with elastic hinge — anastruct models
======================================================
Geometry : two IPE 500 segments, L = 5 m each (total 2L = 10 m)
Material  : E = 210 000 MPa = 210 000 N/mm² (steel)
Section   : IPE 500  ->  I = 48 200 cm4,  A = 116 cm2
Load      : P = 1 kN transverse (Y direction) at the free tip

Unit system : kN  m  kNm  (all inputs and outputs)

  E  = 210 000 N/mm²  =  210 000 * 1 000 kN/m²  =  210 000 000 kN/m²
  I  = 48 200 cm4     =  48 200 * 1e-8 m4        =  4.820 * 10⁻⁴ m4
  EI = 210 000 000 * 4.820 * 10⁻⁴               =  101 220 kNm²

Structural models
-----------------
  1  Continuous cantilever, 2L = 10 m         reference
  2  Rigid UY support at hinge                 propped cantilever
  3  Elastic UY spring to ground at hinge      intermediate spring prop, k_uy = 5 000 kN/m
  4  Rigid UY + RZ spring at hinge             pin support + rotational spring, k_rz = 1 000 kNm/rad
      NOTE: anastruct's add_support_spring(translation=3, k) automatically adds a rigid
      UY roller at that node in addition to the rotational spring.  Model 4 therefore
      represents the most complete elastic hinge: fixed in translation, spring in rotation.

Unit conversion reminder
------------------------
  k_rz [kNm/rad] = k_rz [kNm/deg] * 180/π  =  k_rz [kNm/deg] * 57.296
  k_rz [kNm/deg] = k_rz [kNm/rad] * π/180  =  k_rz [kNm/rad] * 0.01745
"""

# ---------------------------------------------------------------------------
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from anastruct import SystemElements

# ---------------------------------------------------------------------------
# 0.  Cross-section and geometry
# ---------------------------------------------------------------------------
L    = 5.0                   # segment length [m]  (2 segments -> total 10 m)
P    = 1.0                   # transverse tip load [kN]

E    = 210_000 * 1_000       # elastic modulus [kN/m²]  (210 000 MPa → *1 000)
I    = 48_200 * 1e-8         # second moment of area [m4]  (48 200 cm4 → *1e-8)
A    = 116 * 1e-4            # cross-sectional area [m2]  (116 cm2 → *1e-4)

EI   = E * I                 # 101 220 kNm²
EA   = E * A                 # 2 436 000 kN

k_uy = 5_000.0               # UY spring stiffness [kN/m]
k_rz = 1_000.0               # RZ spring stiffness [kNm/rad]

# ---------------------------------------------------------------------------
# 1.  Build and solve models
# ---------------------------------------------------------------------------

def build_and_solve(rigid_uy=False, k_uy_sup=None, k_rz_sup=None):
    """
    Assemble a two-element horizontal cantilever and solve.

    Parameters
    ----------
    rigid_uy  : add a rigid roller support in Y at the hinge node (node 2)
    k_uy_sup  : UY spring stiffness to ground at hinge [kN/m]
    k_rz_sup  : RZ spring stiffness to ground at hinge [kNm/rad]
                (anastruct automatically also adds a rigid UY roller when
                 translation=3 spring is applied)
    """
    ss = SystemElements()
    ss.add_element([[0.0, 0.0], [L,   0.0]], EA=EA, EI=EI)
    ss.add_element([[L,   0.0], [2*L, 0.0]], EA=EA, EI=EI)

    ss.add_support_fixed(node_id=1)            # wall: UX = UY = RZ = 0

    if rigid_uy:
        ss.add_support_roll(node_id=2, direction=2)   # UY = 0, RZ free

    if k_uy_sup is not None:
        # translation=2 -> Y spring.  Note: leaves RZ free.
        ss.add_support_spring(node_id=2, translation=2, k=k_uy_sup)

    if k_rz_sup is not None:
        # translation=3 -> RZ spring.
        # anastruct implicitly also zeros UY at this node (acts as rigid UY roller).
        ss.add_support_spring(node_id=2, translation=3, k=k_rz_sup)

    ss.point_load(node_id=ss.id_last_node, Fy=-P)   # tip load, downward
    ss.solve()

    tip   = ss.get_node_displacements(ss.id_last_node)
    hinge = ss.get_node_displacements(2)

    # Collect element results for plotting
    x_all, w_all, M_all = [], [], []
    for ei in [1, 2]:
        res  = ss.get_element_results(element_id=ei, verbose=True)
        n    = len(res["wtot"])
        x_all.extend(np.linspace((ei-1)*L, ei*L, n))
        w_all.extend(res["wtot"])    # total transverse displacement [m], downward positive
        M_all.extend(res["M"])       # bending moment [kNm]

    return {
        "u_tip_m"   : tip["uy"],           # negative = downward
        "phi_hinge" : hinge["phi_z"],      # [rad]
        "u_hinge_m" : hinge["uy"],         # [m]
        "x"  : np.array(x_all),
        "w"  : np.array(w_all),
        "M"  : np.array(M_all),
        "ss" : ss,
    }


models_cfg = [
    ("1 — Continuous (reference)",      dict()),
    ("2 — Rigid UY support at hinge",   dict(rigid_uy=True)),
    (f"3 — UY spring  k={k_uy:.0f} kN/m",  dict(k_uy_sup=k_uy)),
    (f"4 — Rigid UY + RZ spring  k={k_rz:.0f} kNm/rad",
                                         dict(k_rz_sup=k_rz)),
]

results = []
for label, cfg in models_cfg:
    r = build_and_solve(**cfg)
    r["label"] = label
    results.append(r)

# ---------------------------------------------------------------------------
# 2.  Analytical verification
# ---------------------------------------------------------------------------

def theory_continuous():
    """u_tip = P (2L)³ / (3 EI)"""
    return P * (2*L)**3 / (3*EI)


def theory_propped_rigid():
    """
    Force method, primary = 2L cantilever, redundant = prop reaction R.

    Compatibility at x=L:  delta_L0 = R * f_LL
       delta_L0 = deflection at x=L due to P at x=2L
                = P L² (3·2L - L) / (6 EI)  = 5 P L³ / (6 EI)

       f_LL    = deflection at x=L due to unit upward load at x=L
                = L³ / (3 EI)

    Tip influence (deflection at x=2L due to unit upward load at x=L):
       f_tip   = L² (3·2L - L) / (6 EI) = 5 L³ / (6 EI)
    """
    delta_L0 = 5*P*L**3 / (6*EI)
    f_LL     = L**3 / (3*EI)
    R        = delta_L0 / f_LL                       # = 5P/2 = 2.5 kN
    u_tip    = P*(2*L)**3/(3*EI) - R*5*L**3/(6*EI)
    return u_tip, R


def theory_uy_spring(k):
    """
    Propped cantilever with elastic UY spring k to ground at x=L.
    Same force method as above but spring adds 1/k to flexibility:

       R = delta_L0 / (f_LL + 1/k)
    """
    delta_L0 = 5*P*L**3 / (6*EI)
    f_LL     = L**3 / (3*EI)
    R        = delta_L0 / (f_LL + 1.0/k)
    u_tip    = P*(2*L)**3/(3*EI) - R*5*L**3/(6*EI)
    return u_tip, R


def theory_rigid_uy_rz_spring(k_rot):
    """
    Fixed at x=0, rigid UY and elastic RZ spring at x=L, tip load P at x=2L.
    Two redundants: R (prop reaction) and M_h (spring moment).

    Compatibility:
      (1)  delta at x=L = 0             [rigid UY]
      (2)  slope  at x=L = M_h / k_rot   [spring law]

    Flexibility coefficients (2L cantilever, forces at x=L):
      f_dd = L³/(3EI)          delta at L due to unit R at L
      f_dm = L²/(2EI)          delta at L due to unit M_h at L
      f_md = L²/(2EI)          slope  at L due to unit R at L
      f_mm = L/EI              slope  at L due to unit M_h at L

    System:
      [ f_dd        f_dm        ] [R  ]   [delta_L0]
      [ f_md   f_mm + 1/k_rot  ] [M_h] = [theta_L0]

    Tip influence:
      delta_tip per unit R at L    = 5L³/(6EI)
      delta_tip per unit M_h at L  = L²/EI
    """
    delta_L0 = 5*P*L**3 / (6*EI)
    theta_L0 = 3*P*L**2 / (2*EI)

    f_dd = L**3 / (3*EI)
    f_dm = L**2 / (2*EI)
    f_md = L**2 / (2*EI)
    f_mm = L    / EI

    A_mat = np.array([[f_dd, f_dm            ],
                      [f_md, f_mm + 1/k_rot  ]])
    b_vec = np.array([delta_L0, theta_L0])
    R, M_h = np.linalg.solve(A_mat, b_vec)

    u_tip = (P*(2*L)**3/(3*EI)
             - R   * 5*L**3/(6*EI)
             - M_h * L**2/EI)
    return u_tip, R, M_h


# Compute analytical values
th1         = theory_continuous()
th2, R2     = theory_propped_rigid()
th3, R3     = theory_uy_spring(k_uy)
th4, R4, M4 = theory_rigid_uy_rz_spring(k_rz)

theory_vals = [th1, th2, th3, th4]

# ---------------------------------------------------------------------------
# 3.  Console output
# ---------------------------------------------------------------------------

deg = math.pi / 180

print("=" * 70)
print("CANTILEVER BEAM WITH ELASTIC HINGE — anastruct + analytical")
print("=" * 70)
print()
print(f"Section     :  IPE 500")
print(f"I           :  {48200:,} cm4  =  {I:.4e} m4")
print(f"A           :  {116} cm2    =  {A:.4e} m2")
print()
print(f"E           :  210 000 MPa")
print(f"            =  210 000 N/mm²")
print(f"            =  210 000 * 1 000  kN/m²  =  {E:,.0f} kN/m²")
print()
print(f"EI          =  {E:.3e} * {I:.4e}  =  {EI:,.0f} kNm²")
print(f"EA          =  {E:.3e} * {A:.4e}  =  {EA:,.0f} kN")
print()
print(f"L per seg.  :  {L} m      total 2L = {2*L} m")
print(f"P (tip)     :  {P} kN  transverse (Y)")
print()
print(f"k_uy        :  {k_uy:,.0f} kN/m")
print(f"k_rz        :  {k_rz:,.0f} kNm/rad")
print(f"            =  {k_rz/deg:.2f} kNm/deg   [÷ (π/180) = * {1/deg:.4f}]")
print(f"  (general) :  k [kNm/rad] = k [kNm/deg] * 180/π  =  k [kNm/deg] * {180/math.pi:.4f}")
print()

# Comparison table
print(f"{'Model':<44}  {'FEM [mm]':>9}  {'Theory [mm]':>12}  {'Diff %':>7}")
print("-" * 76)
for r, th in zip(results, theory_vals):
    fem  = abs(r["u_tip_m"]) * 1000
    thmm = abs(th) * 1000
    diff = abs(fem - thmm) / thmm * 100
    print(f"  {r['label']:<42}  {fem:>9.4f}  {thmm:>12.4f}  {diff:>6.2f}%")
print("=" * 76)

# Redundant forces
print()
print("Redundant forces (analytical force method):")
print(f"  Model 2 — prop reaction         R   =  {R2:.4f} kN")
print(f"  Model 3 — prop reaction         R   =  {R3:.4f} kN")
print(f"            spring compression        =  {R3/k_uy*1000:.4f} mm  (= R / k_uy)")
print(f"  Model 4 — prop reaction         R   =  {R4:.4f} kN")
print(f"            spring moment         M_h =  {M4:.4f} kNm")
print(f"            hinge rotation         θ  =  {M4/k_rz*1000:.4f} mrad  (= M_h / k_rz)")

# Sensitivity table
print()
print("Sensitivity of tip deflection to spring stiffness  (P = 1 kN)")
print(f"  {'k':>22}  {'UY spring [mm]':>16}  {'RZ + rigid UY [mm]':>20}")
print("  " + "-" * 62)
for k in [50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 50_000, 200_000]:
    u_uy, _ = theory_uy_spring(k)
    u_rz, _, _ = theory_rigid_uy_rz_spring(k)
    print(f"  {k:>22,.0f}  {abs(u_uy)*1000:>16.4f}  {abs(u_rz)*1000:>20.4f}")

# # ---------------------------------------------------------------------------
# # 4.  Plots
# # ---------------------------------------------------------------------------

# COLORS = ["#185FA5", "#3B8BD4", "#854F0B", "#0F6E56"]
# LW     = 1.8

# fig = plt.figure(figsize=(14, 11))
# fig.suptitle(
#     "Cantilever beam — elastic hinge models\n"
#     r"IPE 500 $\;$ EI = 101 220 kNm² $\;$ L = 5 m per segment $\;$ P = 1 kN transverse",
#     fontsize=11, fontweight="bold", y=0.99,
# )
# gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.40)

# # ── A: Deflected shapes ───────────────────────────────────────────────────
# ax = fig.add_subplot(gs[0, :])
# for r, clr in zip(results, COLORS):
#     ax.plot(r["x"], r["w"] * 1000, color=clr, lw=LW, label=r["label"])
# ax.axhline(0, color="k", lw=0.5, ls="--")
# ax.axvline(L, color="gray", lw=0.8, ls=":", alpha=0.6, label="Hinge node  x = 5 m")
# ax.set_xlabel("x [m]")
# ax.set_ylabel("Deflection [mm]  (↓ positive)")
# ax.set_title("Deflected shapes")
# ax.legend(fontsize=8, loc="lower left")
# ax.invert_yaxis()
# ax.grid(True, alpha=0.25)

# # ── B: Tip deflection bar chart ───────────────────────────────────────────
# ax2 = fig.add_subplot(gs[1, 0])
# fem_mm = [abs(r["u_tip_m"]) * 1000 for r in results]
# th_mm  = [abs(t) * 1000 for t in theory_vals]
# xp     = np.arange(len(results))
# wb     = 0.33

# ax2.bar(xp - wb/2, fem_mm, width=wb, label="FEM (anastruct)",
#         color=COLORS, alpha=0.85, edgecolor="k", lw=0.5)
# ax2.bar(xp + wb/2, th_mm,  width=wb, label="Analytical",
#         color=COLORS, alpha=0.35, edgecolor="k", lw=0.8)
# ax2.set_xticks(xp)
# ax2.set_xticklabels([f"M{i+1}" for i in range(len(results))], fontsize=9)
# ax2.set_ylabel("Tip deflection [mm]")
# ax2.set_title("Tip deflection  (solid = FEM, light = theory)")
# ax2.legend(fontsize=8)
# ax2.grid(axis="y", alpha=0.3)
# for xi, (fv, tv) in enumerate(zip(fem_mm, th_mm)):
#     ax2.text(xi - wb/2, fv + 0.005, f"{fv:.4f}", ha="center", va="bottom", fontsize=6.5)
#     ax2.text(xi + wb/2, tv + 0.005, f"{tv:.4f}", ha="center", va="bottom",
#              fontsize=6.5, color="dimgray")

# # ── C: UY spring sensitivity ──────────────────────────────────────────────
# ax3 = fig.add_subplot(gs[1, 1])
# k_rng  = np.logspace(1, 6, 300)
# u_uy_c = [abs(theory_uy_spring(k)[0]) * 1000 for k in k_rng]
# u_cont = abs(theory_continuous()) * 1000
# u_prop = abs(theory_propped_rigid()[0]) * 1000

# ax3.semilogx(k_rng, u_uy_c, color=COLORS[2], lw=2, label="UY spring model")
# ax3.axhline(u_cont, color=COLORS[0], ls="--", lw=1,
#             label=f"Continuous (k→0): {u_cont:.3f} mm")
# ax3.axhline(u_prop, color=COLORS[1], ls="--", lw=1,
#             label=f"Rigid prop (k→∞): {u_prop:.3f} mm")
# ax3.axvline(k_uy, color="gray", ls=":", lw=1.2)
# ax3.scatter([k_uy], [abs(theory_uy_spring(k_uy)[0])*1000],
#             color=COLORS[2], zorder=5, s=50,
#             label=f"k={k_uy:.0f}: {abs(theory_uy_spring(k_uy)[0])*1000:.3f} mm")
# ax3.set_xlabel("k_uy [kN/m]")
# ax3.set_ylabel("Tip deflection [mm]")
# ax3.set_title("Sensitivity — UY spring stiffness")
# ax3.legend(fontsize=8)
# ax3.grid(True, alpha=0.25)

# # ── D: RZ spring sensitivity ──────────────────────────────────────────────
# ax4 = fig.add_subplot(gs[2, 0])
# u_rz_c = [abs(theory_rigid_uy_rz_spring(k)[0]) * 1000 for k in k_rng]
# u_prop_only = abs(theory_propped_rigid()[0]) * 1000  # k_rz -> 0 limit

# ax4.semilogx(k_rng, u_rz_c, color=COLORS[3], lw=2, label="Rigid UY + RZ spring")
# ax4.axhline(u_prop_only, color=COLORS[1], ls="--", lw=1,
#             label=f"Rigid UY, RZ free (k→0): {u_prop_only:.3f} mm")
# ax4.axhline(u_prop, color=COLORS[1], ls="-.", lw=1, alpha=0.6,
#             label=f"Rigid UY, RZ fixed (k→∞): {u_prop:.3f} mm")
# ax4.axvline(k_rz, color="gray", ls=":", lw=1.2)
# ax4.scatter([k_rz], [abs(theory_rigid_uy_rz_spring(k_rz)[0])*1000],
#             color=COLORS[3], zorder=5, s=50,
#             label=f"k={k_rz:.0f}: {abs(theory_rigid_uy_rz_spring(k_rz)[0])*1000:.3f} mm")
# ax4.set_xlabel("k_rz [kNm/rad]")
# ax4.set_ylabel("Tip deflection [mm]")
# ax4.set_title("Sensitivity — RZ spring stiffness\n(with rigid UY restraint at hinge)")
# ax4.legend(fontsize=7.5)
# ax4.grid(True, alpha=0.25)

# # ── E: Bending moment diagrams ────────────────────────────────────────────
# ax5 = fig.add_subplot(gs[2, 1])
# for r, clr in zip(results, COLORS):
#     ax5.plot(r["x"], r["M"], color=clr, lw=LW, label=r["label"])
# ax5.axhline(0, color="k", lw=0.5)
# ax5.axvline(L, color="gray", lw=0.8, ls=":", alpha=0.6)
# ax5.set_xlabel("x [m]")
# ax5.set_ylabel("Bending moment [kNm]")
# ax5.set_title("Bending moment diagrams")
# ax5.legend(fontsize=7.5)
# ax5.grid(True, alpha=0.25)

# out_path = "/mnt/user-data/outputs/cantilever_hinge.png"
# plt.savefig(out_path, dpi=150, bbox_inches="tight")
# print(f"\nFigure saved ->  {out_path}")