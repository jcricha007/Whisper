"""Plain-language help for study accuracy targets and resource limits."""

SETTING_HELP = {
    "max_time_levels": "Maximum time-step levels for transient studies. Each level repeats the same physical duration and startup exclusion with a smaller time step. At least four levels are required to pass two successive three-level uncertainty estimates. Steady studies ignore this setting.",
    "time_refinement_ratio": "Divides the physical time step by this whole-number ratio (2 to 4) at each temporal refinement. Physical steps and averaging-window samples increase by the same factor. The study allocates at most 25% of the mesh allowance to time-step uncertainty. Steady studies ignore this setting.",
    "initialize_from_previous_mesh": (
        "Uses a converged solution from the nearest compatible coarser mesh in this study as the "
        "initial flow field for a finer mesh. SU2 interpolates the binary restart onto the new mesh. "
        "The operating conditions, solver settings and model parameters must match. This can reduce "
        "startup iterations; a calibration trial with changed parameters starts from freestream "
        "unless a matching coarser solution already exists.\n\n"
        "The first mesh, or a case without a compatible saved solution, starts from freestream. "
        "Each mesh has its own iteration history and must meet all existing residual, coefficient, "
        "mesh and wall-resolution checks. Interpolation can initially increase residuals; speedup "
        "is not guaranteed. The residual-reduction requirement still applies unless the initial "
        "residual is already below the absolute threshold.\n\n"
        "Disabled by default and saved with the study setup. Requires SU2 binary-restart "
        "interpolation support (verified with SU2 8.5.0). With MPI, use an even number of processes; "
        "serial execution can use any supported OpenMP thread count."),
    "residual_log10": (
        "Sets how small the remaining equation imbalance must be before a case can pass. "
        "SU2 reports these RMS residuals on a log10 scale: -7 means 10^-7, and -8 is ten times smaller. "
        "Every reported RMS residual must be at or below this threshold over the recent stability window. "
        "With a threshold of -7, -8 passes and -6 fails.\n\n"
        "More negative values are stricter and may require longer runs. Less negative values are easier "
        "to reach. Start with the default -7, then judge it alongside coefficient stability; small residuals "
        "alone do not prove that lift and drag have settled or that the mesh is adequate."),
    "residual_reduction": (
        "Requires residuals to drop by this many powers of ten between the initial and recent stability "
        "windows. A value of 4 means a 10,000-fold reduction. Both this reduction and the maximum "
        "residual threshold must pass.\n\n"
        "A residual that starts below the residual threshold does not need this additional drop. "
        "Increase the value to demand more improvement; decrease it if a well-converged case started "
        "with already small residuals. This setting measures progress, not coefficient accuracy."),
    "stability_window": (
        "Sets how many recent solver iterations are used to decide whether the coefficients have settled. "
        "The study compares the average over the latest window with the average over the preceding "
        "window, and checks oscillations within the latest window.\n\n"
        "In Significant figures mode, every coefficient value across both windows must round to the same "
        "requested significant figures.\n\n"
        "For 50, at least 100 iterations are needed for these checks. Larger windows are less likely "
        "to accept a brief quiet period, but take longer to fill. Use at least 5, and set the maximum "
        "iterations to at least twice this value. The convergence check interval controls how often "
        "these windows are assessed; it does not change their length."),
    "convergence_check_interval": (
        "Sets how many solver iterations separate full convergence checks. The default is 100. "
        "For example, 200 checks at 200, 400, 600 and so on, under the same total iteration ceiling. "
        "The first check waits until enough history exists for both stability windows, and a final "
        "check always runs at the maximum, even if it is not a multiple of the interval.\n\n"
        "At each check the solver exits normally and saves its solution. If residuals, residual "
        "reduction or coefficient stability still fail, the same case resumes from that solution. "
        "Larger intervals reduce save/restart overhead but may continue past the first acceptable "
        "solution. Smaller intervals can stop sooner but cause more pauses. Live output continues "
        "between checks. Use a positive whole number; this is separate from the stability window.\n\n"
        "Checks relaunch SU2 from its saved solution. With Adaptive CFL enabled in Run, the adaptive "
        "controller can reset and change the residual trajectory. Fixed CFL avoids that controller "
        "reset; a larger interval reduces the number of restarts. Your Run settings are retained."),
    "refinement_ratio": (
        "Controls how much smaller mesh spacing becomes at each new mesh level. A ratio of 1.5 "
        "divides the spacing by 1.5 each time, making it about two-thirds of its previous value. "
        "Surface, fluid-volume and first wall-cell spacing are refined; the overall boundary-layer "
        "thickness is preserved.\n\n"
        "Larger ratios make bigger jumps in cost and resolution. Smaller ratios increase resolution "
        "more gradually and may need more levels. Start with 1.5; the supported range is 1.2 to 2.5. "
        "The study keeps the outer-domain size fixed."),
    "max_y_plus": (
        "Limits the largest wall y+ reported by a viscous case. y+ expresses the first near-wall cell's "
        "distance in wall-scaled units, so it helps check whether the near-wall mesh is fine enough. "
        "This workflow uses wall-resolved viscous models; 1 is its default target.\n\n"
        "A lower limit demands finer wall cells and can increase mesh cost. If the check fails, review "
        "the first-cell height and boundary-layer mesh. Raising the limit changes the acceptance target; "
        "it does not improve the mesh. Euler cases do not use this check."),
    "max_iterations": (
        "Sets the single total iteration ceiling for each case. A maximum of 4,000 starts "
        "one case with up to 4,000 total iterations; with a check interval of 100, it can stop "
        "at 1,900 if all convergence checks pass. "
        "There are no separate starting budgets or doubled iteration stages.\n\n"
        "SU2 saves its final files at each scheduled check. The study verifies all residuals, "
        "residual reduction and coefficient stability. If those checks still fail, it continues from "
        "the saved solution using only the remaining iterations under the same ceiling. "
        "History and the original residual baseline are retained. The maximum must be at least "
        "twice the stability window. Reaching it without passing the checks stops the case; "
        "it does not make an unstable result acceptable."),
    "fd_step": (
        "Sets how far the optimizer perturbs a calibration input to measure how the CFD results respond. "
        "The step is a fraction of that input's allowed range: 0.05 means 5% of the range, not "
        "5% of the current value. For inputs using Log scale, the fraction is measured in log space.\n\n"
        "Too small a step can make solver noise dominate the measured response. Too large a step "
        "can miss local behavior. Start with 0.05; the supported maximum is 0.25. These probe runs "
        "also count toward the calibration evaluation limit."),
    "workers": (
        "Sets how many independent operating points may be solved at the same time. This can reduce "
        "the total study time when several points are available. It does not split one CFD case "
        "across more cores; OpenMP and MPI control that separately.\n\n"
        "Approximate CPU demand is concurrent points × MPI processes per case × OpenMP threads "
        "per process. Serial mode uses one process. For example, two points with two OpenMP "
        "threads each use about four CPU threads. More concurrent points also use more RAM. "
        "Meshing and dependent study stages keep their existing sequencing."),
    "max_evaluations": (
        "Limits the number of calibration evaluations across all calibration cycles. One evaluation "
        "tests one set of input parameters against all training operating points, so it can require "
        "several CFD solves. Sensitivity probes and trial parameter changes also count.\n\n"
        "Increase this if the fit is still improving when the budget ends. More evaluations mean "
        "more computation, and cannot guarantee that the chosen model or parameters can match "
        "the measurements. This limit does not count mesh-refinement checks as calibration evaluations. "
        "Use an integer of at least 3."),
    "max_levels": (
        "Limits how many mesh levels can be generated, counting the starting mesh as level 0. "
        "For 8, levels 0 through 7 are available. The study compares rolling groups of three "
        "meshes and requires two successive groups to pass, so at least four levels are needed.\n\n"
        "Increase this if the finest available meshes still need refinement, provided the cell "
        "and time budgets allow it. Hitting the limit without passing the checks stops the study "
        "without declaring mesh convergence."),
    "max_mesh_cycles": (
        "Limits the number of calibration-and-verification cycles. After fitting on a mesh, the "
        "study checks that the fitted result is still sufficiently independent of mesh resolution. "
        "If verification requires a finer production mesh, the parameters must be fitted again "
        "on that mesh.\n\n"
        "Increase this when final verification keeps requiring another calibration cycle. Each "
        "cycle can add substantial work and shares the overall mesh, evaluation and time limits. "
        "A value of 1 permits one cycle; it cannot complete a required second calibration."),
    "max_cells": (
        "Sets the maximum number of cells allowed in any generated mesh. Finer meshes generally "
        "need more RAM and longer CFD solves, so this puts a ceiling on the mesh size accepted "
        "by the study.\n\n"
        "The cell count is checked after Gmsh finishes generating the mesh. This setting does "
        "not interrupt mesh generation or prevent it from temporarily exceeding your available "
        "resources. If the generated mesh is too large, the study stops. Set this from mesh "
        "sizes your computer can handle, rather than using it as an accuracy target."),
    "case_timeout_s": (
        "Limits elapsed time for one operating point and parameter set, including all of its "
        "saved-solution continuations. The timer does not restart when a case continues. "
        "Separate concurrent cases each have their own timer.\n\n"
        "Enter seconds: 3,600 is one hour. Increase the limit when a useful case needs longer "
        "to converge. Lower it to stop slow or stalled cases sooner. Generating the shared mesh "
        "is covered by the total study timer, not this per-case timer."),
    "total_timeout_s": (
        "Limits elapsed time for the entire study, including mesh generation, CFD solves, retries "
        "and any calibration and verification cycles. It measures wall-clock time, not the sum "
        "of CPU time used by concurrent processes.\n\n"
        "Enter seconds: 86,400 is 24 hours. Choose a limit that allows the planned work to finish. "
        "Running solver processes are stopped when a time limit is detected; active mesh generation "
        "finishes before the limit is checked again. Reaching a time limit retains diagnostics "
        "but does not declare convergence."),
}


def setting_help(key: str, *, mesh_only: bool) -> str:
    text = SETTING_HELP[key]
    if key == "max_levels" and not mesh_only:
        text += "\n\nInitial refinement and final verification share the same mesh family and level limit."
    return text


def decimal_precision_help(*, mesh_only: bool) -> str:
    text = (
        "Choose Decimal places in Accuracy input to enter precision targets for CL, CD and CM. "
        "The selector shows only the chosen inputs, keeping entries in the other modes. "
        "Decimal inputs replace "
        "absolute and relative tolerances. Use a whole number from 0 to 8. For example, 2 decimal "
        "places requests grid uncertainty within 0.005; 4 places requests 0.00005.\n\n"
        "The run allowance is automatically one tenth of the grid allowance. For 2 places, "
        "consecutive stability-window averages must differ by at most 0.0005 and the latest "
        "window's peak-to-peak variation must be at most 0.001. Relative contributions are zero. "
        "These allowances are derived automatically. Choose Tolerance values to return to your custom "
        "tolerance entries.\n\n"
        "This controls numerical precision rather than comparing rounded display text. Values near "
        "a rounding boundary can still show different last digits. Residuals, mesh convergence, "
        "wall resolution and runtime limits still apply. Moment is monitored only when selected.")
    if not mesh_only:
        text += ("\n\nExperimental fit tolerances remain separate. The effective grid allowance can "
                 "be tightened to 25% of a measurement's fit allowance, including per-row overrides. "
                 "Run allowances are tightened automatically to satisfy the 10% rule for all points.")
    return text


def significant_precision_help(*, mesh_only: bool) -> str:
    text = (
        "Choose Significant figures in Accuracy input. Enter 1 to 8 figures separately for CL, CD and CM. "
        "Other modes' entries are retained.\n\n"
        "Round each coefficient to the requested significant figures. For 2 figures, 0.188428 rounds "
        "to 0.19. A first discarded digit of 5 or greater rounds up in magnitude. The coefficient is "
        "stable when every value across the latest two stability windows rounds to the same value. "
        "Changes in later digits do not delay coefficient convergence, and no extra drift tolerance is applied. "
        "In transient runs this rule applies to time-averaged coefficients, including averaging-duration checkpoints.\n\n"
        "The grid allowance is half of the last requested significant digit, evaluated at the coefficient's "
        "current magnitude. With 3 figures, a value of 1.23 allows 0.005, 0.0123 allows 0.00005, and "
        "0.00123 allows 0.000005. Negative values use their magnitude. The allowance changes at powers of ten.\n\n"
        "Grid allowances near zero are handled automatically. Rounding still uses the requested figures. "
        "Grid uncertainty uses the fine-mesh coefficient. Residual, grid and wall-resolution checks "
        "and runtime limits still apply. Moment is monitored only when selected.")
    if not mesh_only:
        text += ("\n\nExperimental fit allowances remain separate and can tighten grid acceptance to "
                 "25% of the measurement's allowance. Coefficient stability still uses the requested rounded digits.")
    return text


def coefficient_help(quantity: str, *, mesh_only: bool) -> str:
    names = {"cl": "CL is the dimensionless lift coefficient.",
             "cd": "CD is the dimensionless drag coefficient.",
             "cm": "CM is the dimensionless pitching-moment coefficient (SU2 CMz)."}
    text = names[quantity] + " These tolerances are in coefficient values, not newtons or newton-metres."
    if quantity == "cm":
        text += (" Moment is assessed only when Also require moment is enabled in Setup." if mesh_only else
                 " Moment is used only for operating points with a supplied CM measurement.")
    else:
        text += " Each solve checks both lift and drag stability, even when only one is the main output of interest."
    return text


def tolerance_help(group: str, part: str, quantity: str, *, mesh_only: bool) -> str:
    purpose = {
        "fit": "Sets the allowed difference between the CFD coefficient and its experimental measurement.",
        "grid": "Sets the allowed uncertainty in this coefficient due to mesh resolution, estimated from three mesh levels.",
        "iteration": "Sets how much this coefficient may drift while one CFD case is solving. The averages of two "
                     "successive windows must differ by no more than this tolerance; the latest window's "
                     "peak-to-peak oscillation may be up to twice it.",
    }
    amount = ("Absolute tolerance is a fixed allowance in coefficient units. Keep it positive so the "
              "target still makes sense when a coefficient is near zero." if part == "absolute" else
              "Relative tolerance scales with the magnitude of the coefficient. Enter a fraction: "
              "0.01 means 1%, not 0.01%. Zero removes the relative contribution.")
    text = (purpose[group] + "\n\n" + amount + " The total allowance is absolute + relative × |coefficient|. "
            "For example, absolute 0.0001 and relative 0.01 at CD = 0.02 give an allowance of 0.0003. "
            "Smaller tolerances are stricter and usually require more computation.")
    if group == "fit":
        text += "\n\nThe reference is the measured coefficient. A per-row *_tol in the data overrides this "
        text += "combined allowance for that row. Choose values consistent with the measurement uncertainty."
    elif group == "grid":
        text += ("\n\nThe reference is the CFD coefficient. Run stability tolerances must be no more than "
                 "10% of the grid tolerance." if mesh_only else
                 "\n\nThe reference is the measured coefficient. The effective grid allowance is also capped "
                 "at 25% of the fit allowance for that point. Run stability tolerances must be no more "
                 "than 10% of this effective grid allowance.")
    else:
        text += "\n\nThe reference is the recent average CFD coefficient. This controls iteration stability "
        text += "within one solve; grid tolerance controls changes between meshes. "
        text += ("Keep the run allowance at or below 10% of the grid allowance." if mesh_only else
                 "Keep the run allowance at or below 10% of the effective grid allowance, which may "
                 "be tightened by the experimental fit target.")
    return text + "\n\n" + coefficient_help(quantity, mesh_only=mesh_only)
