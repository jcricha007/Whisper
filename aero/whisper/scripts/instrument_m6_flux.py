"""Add serial diagnostic output to a disposable, exact SU2 8.5.0 source tree."""
import argparse
import hashlib
from pathlib import Path

SOURCE = "dd8de28ffdd366574d59360026d458a854e4020ecdee819e2789f6cfc4cd6372"
CONFIG = "d6a00ab96d177ab29274f090292a3806d62452fd1883f54f599756b5eec15c9f"


def msvc_compat(path):
    """MSVC std::array iterators are not raw pointers. Use the standard data accessor."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG:
        raise ValueError("Expected an unmodified SU2 8.5.0 CConfig.cpp")
    for name in (b"flame_init", b"spark_init"):
        key = b"flamelet_ParsedOptions." + name
        raw = raw.replace(key + b".begin());", key + b".data());")
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())


def instrument(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Expected an unmodified SU2 8.5.0 CEulerSolver.cpp")
    text = raw.decode("utf-8")
    text = text.replace('#include "../../include/output/CTurboOutput.hpp"', r'''#include "../../include/output/CTurboOutput.hpp"
#include <cstdio>
#include <cstdlib>
#if defined(_OPENMP) || defined(HAVE_MPI)
#error M6 flux observer requires a serial build
#endif
namespace {
struct M6Sum {
  double sum = 0, correction = 0;
  void add(double value) {
    const double y = value - correction, next = sum + y;
    correction = (next - sum) - y;
    sum = next;
  }
};
}''')
    i = text.index("void CEulerSolver::BC_Far_Field(")
    j = text.index("void CEulerSolver::BC_Riemann(", i)
    far = text[i:j]
    far = far.replace("SU2_ZONE_SCOPED", """SU2_ZONE_SCOPED
  M6Sum incoming, outgoing, viscousMass;
  unsigned long observed = 0;""", 1)
    far = far.replace("LinSysRes.AddBlock(iPoint, residual);", """LinSysRes.AddBlock(iPoint, residual);
      const double convMass = residual.residual[0];
      double faceMass = convMass;""")
    far = far.replace("LinSysRes.SubtractBlock(iPoint, residual);", """LinSysRes.SubtractBlock(iPoint, residual);
        faceMass -= residual.residual[0];
        viscousMass.add(std::abs(residual.residual[0]));""")
    far = far.replace("    }\n  }\n  END_SU2_OMP_FOR", """      if (faceMass < 0) incoming.add(-faceMass);
      else outgoing.add(faceMass);
      ++observed;
    }
  }
  END_SU2_OMP_FOR
  std::printf("M6_BOUNDARY,%lu,%lu,%.17g,%.17g,%.17g,%.17g\\n",
              (unsigned long)config->GetInnerIter(), observed, incoming.sum, outgoing.sum,
              viscousMass.sum, config->GetDensity_Ref()*config->GetVelocity_Ref());""")
    text = text[:i] + far + text[j:]
    text = text.replace("  PrepareImplicitIteration_impl(precond, geometry, config);", r'''  M6Sum signedMass, absoluteMass, squareMass;
  for (unsigned long p = 0; p < nPointDomain; ++p) {
    const double m = LinSysRes(p, 0);
    signedMass.add(m);
    absoluteMass.add(std::abs(m));
    squareMass.add(m*m);
  }
  std::printf("M6_CONTINUITY,%lu,%lu,%.17g,%.17g,%.17g\n",
              (unsigned long)config->GetInnerIter(), (unsigned long)nPointDomain,
              signedMass.sum, absoluteMass.sum, std::sqrt(squareMass.sum/nPointDomain));
  PrepareImplicitIteration_impl(precond, geometry, config);''')
    for key in ("M6_BOUNDARY,", "M6_CONTINUITY,", "faceMass -=", "const double convMass", "struct M6Sum"):
        if text.count(key) != 1:
            raise ValueError("Expected exactly one instrumentation site for " + key)
    path.write_bytes(text.encode("utf-8"))
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--msvc", action="store_true")
    args = parser.parse_args()
    if args.msvc:
        msvc_compat(args.source / "Common/src/CConfig.cpp")
    instrument(args.source / "SU2_CFD/src/solvers/CEulerSolver.cpp")
