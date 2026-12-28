"""Binomial-tree value of the option to defer a development (American-style real option).

Run: python real_option_deferral.py [input file]   (default real_option_deferral_input.txt)

The project value V follows a recombining binomial tree (u = exp(sigma sqrt(dt)), d = 1/u)
with risk-neutral up probability p = (exp(r dt) - d)/(u - d). At each node the owner either
develops now (value V - I) or waits; the option value is the larger of the two, worked
back from the last period. Money is in $MM.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    "V0": Param("present value of the developed project today, $MM", min=0),
    "I": Param("development cost, $MM", min=0),
    "sigma": Param("annual volatility of project value, fraction", min=1e-9),
    "r": Param("risk-free rate, fraction per year", min=0),
    "T": Param("number of periods the decision can be deferred", 2, kind=int, min=1),
    "dt": Param("length of one period, years", 1.0, min=1e-9),
}

def real_option_defer(V0, I, sigma, r, T=2, dt=1.0):
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp(r * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"risk-neutral probability p = {p:.3f} is outside 0-1; raise sigma or shorten dt")
    disc = math.exp(-r * dt)

    V = [[0.0]*(t+1) for t in range(T+1)]
    V[0][0] = V0
    for t in range(1, T+1):
        for i in range(t+1):
            V[t][i] = V0 * (u**i) * (d**(t - i))

    C = [max(V[T][i] - I, 0.0) for i in range(T+1)]

    exercise = [[False]*(t+1) for t in range(T+1)]
    exercise[T] = [V[T][i] - I > 0.0 for i in range(T+1)]

    for t in range(T-1, -1, -1):
        C_next = []
        for i in range(t+1):
            hold = disc * (p * C[i+1] + (1 - p) * C[i])
            ex   = max(V[t][i] - I, 0.0)
            if ex > hold:
                C_next.append(ex)
                exercise[t][i] = True
            else:
                C_next.append(hold)
        C = C_next

    return {"OptionValue": C[0], "ExercisePolicy": exercise, "u": u, "d": d, "p": p}


def main(path="real_option_deferral_input.txt"):
    c = read_parameters(path, SPEC)
    res = real_option_defer(c["V0"], c["I"], c["sigma"], c["r"], c["T"], c["dt"])
    print(f"Develop now (NPV = V0 - I) ($MM): {max(c['V0'] - c['I'], 0.0):.2f}")
    print(f"Defer option value ($MM):        {res['OptionValue']:.2f}")
    print(f"Value of waiting ($MM):          {res['OptionValue'] - max(c['V0'] - c['I'], 0.0):.2f}")
    print(f"u = {res['u']:.4f}, d = {res['d']:.4f}, risk-neutral up prob p = {res['p']:.4f}")
    print("Develop at node (period: down ... up moves):")
    for t, row in enumerate(res["ExercisePolicy"]):
        print(f"  t={t}: " + " ".join("develop" if e else "wait" for e in row))
    return res


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "real_option_deferral_input.txt")
    except (InputError, ValueError) as exc:
        sys.exit(f"Input error: {exc}")
