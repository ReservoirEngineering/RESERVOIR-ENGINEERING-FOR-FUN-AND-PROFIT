import numpy as np

def bubblepoint_pressure(API, T, gas_gravity, Rsb):
    lnRsb = np.log(Rsb)
    ygSP = gas_gravity
    TR = T   # deg F for reservoir
    
    C0 = [-5.48,  1.27,   4.51,   -0.7835]
    C1 = [-0.0378, -0.0449, -10.84, 6.23e-3]
    C2 = [0.281,   4.36e-4, 8.39,  -1.22e-5]
    C3 = [-0.0206, -4.76e-6, -2.34, 1.03e-8]
    
    VAR = [lnRsb, API, ygSP, TR]

    zn = [C0[i]+C1[i]*VAR[i]+C2[i]*VAR[i]**2+C3[i]*VAR[i]**3 for i in range(4)]
    z = sum(zn)
    ln_pb = 7.475 + 0.713*z + 0.0075*z**2
    pb = np.exp(ln_pb)   # psia
    return pb

pb = bubblepoint_pressure(38, 180, 0.7, 465)
print(f'Bubblepoint Pressure (pb): {pb:.1f} psia')