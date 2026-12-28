"""High-level WHISPER execution, convergence, and validation claims."""

from __future__ import annotations

from .models import ResultPackage


def summarize(result: ResultPackage | None) -> list[tuple[str, str, str]]:
    if result is None:
        return [
            ("Solver execution", "NOT RUN", "No SU2 result is loaded in this desktop session."),
            ("Convergence gates", "UNKNOWN", "Convergence cannot be assessed without a result package."),
            ("Aerodynamic coefficients", "MISSING", "No coefficient evidence is loaded."),
            ("Physical validation", "UNKNOWN", "No validation evidence is linked to the current session."),
        ]
    gates = list(result.quality_gates)
    passed = sum(gate.passed for gate in gates)
    status = result.status.value
    return [
        ("Solver execution", "RECORDED", f"Run {result.run_id}; result status {status}; backend {result.backend} {result.backend_version}."),
        ("Convergence gates", "PASS" if gates and passed == len(gates) else "FAIL" if gates else "UNKNOWN",
         f"{passed}/{len(gates)} recorded quality gates pass. Gate results do not establish physical accuracy."),
        ("Aerodynamic coefficients", "AVAILABLE",
         f"CL={result.coefficients.lift}; CD={result.coefficients.drag}; CM={result.coefficients.pitching_moment}."),
        ("Physical validation", "DOCUMENTED" if status == "validated_within_documented_envelope" else "UNKNOWN",
         "The result declares a documented validation envelope." if status == "validated_within_documented_envelope"
         else "This run is not marked validated within a documented envelope."),
    ]
