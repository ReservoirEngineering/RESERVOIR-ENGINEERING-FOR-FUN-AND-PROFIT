
import numpy as np
import matplotlib.pyplot as plt

# Correlation parameters and valid porosity ranges
correlations = {
    "Newman Limestone": {
        "method": "newman",
        "a": 0.853531,
        "b": 1.07538,
        "c": 2.30304e6,
        "range": (0.02, 0.33),
        "style": "k-"
    },
    "Newman Sandstone": {
        "method": "newman",
        "a": 9.73e-5,
        "b": 0.7,
        "c": 79.8181,
        "range": (0.02, 0.23),
        "style": "k--"
    },
    "Hall (1953)": {
        "method": "hall",
        "range": (0.05, 0.30),
        "style": "k-."
    }
}


# Generalized compressibility calculation
def calculate_compressibility(phi, parameters):

    if parameters["method"] == "newman":
        a = parameters["a"]
        b = parameters["b"]
        c = parameters["c"]

        return a / ((1 + b * c * phi) ** (1 / b))

    elif parameters["method"] == "hall":
        return 1.87e-6 * phi ** (-0.415)


# Generalized plotting function
def plot_compressibility(correlations, points=200):

    plt.figure(figsize=(7, 5))
    max_cf = 0

    for name, parameters in correlations.items():

        # Generate porosity values
        phi_min, phi_max = parameters["range"]
        phi = np.linspace(phi_min, phi_max, points)

        # Calculate compressibility
        cf = calculate_compressibility(phi, parameters)

        # Convert units for plotting
        phi_percent = phi * 100
        cf_plot = cf / 1e-6

        max_cf = max(max_cf, cf_plot.max())

        # Plot each correlation
        plt.plot(
            phi_percent,
            cf_plot,
            parameters["style"],
            label=name
        )

    # Graph formatting
    plt.xlabel("Porosity (%)")
    plt.ylabel(
        r"Rock Compressibility ($10^{-6}\,\mathrm{psi}^{-1}$)"
    )

    plt.xlim(0, 33)
    plt.ylim(0, max_cf * 1.1)

    plt.grid(True, which="both", linestyle=":", linewidth=0.5)
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


# Run program
plot_compressibility(correlations)
