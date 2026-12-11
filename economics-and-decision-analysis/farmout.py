
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
import csv

def farmout_emv(
    p_success=0.25,
    V_success=300.0,
    C_dry=30.0,
    wi_out=1.0,
    wi_after=0.5,
    carry_frac=0.80,
    carry_cap=20.0,
    p_overrun=0.20,
    overrun_excess=10.0
):


    """
    Calculate farmout expected monetary values.

    All monetary values are in millions of dollars.

    Assumptions:
    - V_success is the value of a 100% working interest.
    - wi_out is the farmor's original working interest.
    - wi_after is the farmor's retained working interest.
    - The farmee receives wi_out - wi_after.
    - Each party pays its working-interest share of costs.
    - The farmee additionally carries a fraction of the
      farmor's retained share, subject to the carry cap.
    - Success and cost overrun are independent events.
    - No taxes, royalties, or discounting are modeled.
    """

    if not 0 <= p_success <= 1:
        raise ValueError("Success probability must be 0 to 1.")

    if not 0 <= p_overrun <= 1:
        raise ValueError("Overrun probability must be 0 to 1.")

    if not 0 <= wi_after <= wi_out <= 1:
        raise ValueError("Working interests are invalid.")

    if not 0 <= carry_frac <= 1:
        raise ValueError("Carry fraction must be 0 to 1.")

    if min(V_success, C_dry, carry_cap, overrun_excess) < 0:
        raise ValueError("Monetary inputs cannot be negative.")

    wi_farmee = wi_out - wi_after

    def scenario(cost):
        carry = min(carry_frac * wi_after * cost, carry_cap)

        farmor_cost = wi_after * cost - carry
        farmee_cost = wi_farmee * cost + carry

        farmor_emv = (
            p_success * wi_after * V_success - farmor_cost
        )

        farmee_emv = (
            p_success * wi_farmee * V_success - farmee_cost
        )

        no_farmout_emv = (
            p_success * wi_out * V_success - wi_out * cost
        )

        return farmor_emv, farmee_emv, no_farmout_emv

    normal = scenario(C_dry)
    overrun = scenario(C_dry + overrun_excess)

    results = [
        (1 - p_overrun) * normal[i] + p_overrun * overrun[i]
        for i in range(3)
    ]

    return {
        "farmor_emv": results[0],
        "farmee_emv": results[1],
        "no_farmout_emv": results[2],
        "farmor_emv_change": results[0] - results[2]
    }



# -----------------------------------------
# FARMOUT GRAPHICAL USER INTERFACE
# -----------------------------------------

def launch_app():

    root = tk.Tk()
    root.title("Farmout Economic Analysis Calculator")
    root.geometry("850x900")
    root.configure(bg="#f5f5f5")

    # Main title
    title = tk.Label(
        root,
        text="FARMOUT ECONOMIC ANALYSIS",
        font=("Arial", 18, "bold"),
        bg="#f5f5f5"
    )
    title.pack(pady=15)

    subtitle = tk.Label(
        root,
        text="Petroleum Engineering - Farmout Evaluation Tool",
        font=("Arial", 11),
        bg="#f5f5f5"
    )
    subtitle.pack(pady=5)

    # Input section
    input_frame = ttk.LabelFrame(
        root,
        text="Economic Input Parameters",
        padding=15
    )
    input_frame.pack(padx=25, pady=15, fill="x")

    parameters = [
        ("Probability of Success", "0.25"),
        ("Success Value ($MM)", "300"),
        ("Base Drilling Cost ($MM)", "30"),
        ("Original Working Interest", "1.0"),
        ("Retained Working Interest", "0.5"),
        ("Carry Fraction", "0.80"),
        ("Carry Cap ($MM)", "20"),
        ("Probability of Cost Overrun", "0.20"),
        ("Overrun Cost ($MM)", "10")
    ]

    entries = []

    for i, (label_text, default) in enumerate(parameters):

        label = ttk.Label(
            input_frame,
            text=label_text
        )
        label.grid(row=i, column=0, padx=10, pady=5, sticky="w")

        entry = ttk.Entry(input_frame, width=20)
        entry.insert(0, default)
        entry.grid(row=i, column=1, padx=10, pady=5)

        entries.append(entry)

    # Results section
    results_frame = ttk.LabelFrame(
        root,
        text="Economic Analysis Results",
        padding=15
    )
    results_frame.pack(padx=25, pady=10, fill="x")

    results_label = ttk.Label(
        results_frame,
        text="Enter parameters and click Calculate EMV.",
        font=("Arial", 11),
        justify="left"
    )
    results_label.pack(anchor="w")

    # Calculation button
    def calculate():

        try:
            values = [float(entry.get()) for entry in entries]

            results = farmout_emv(*values)

            output = (
                f"Farmor EMV: ${results['farmor_emv']:,.2f} million\n"
                f"Farmee EMV: ${results['farmee_emv']:,.2f} million\n"
                f"No Farmout EMV: ${results['no_farmout_emv']:,.2f} million\n"
                f"Farmor EMV Change: ${results['farmor_emv_change']:,.2f} million"
            )

            results_label.config(text=output)

        except ValueError as error:
            messagebox.showerror(
                "Invalid Input",
                str(error)
            )

    calculate_button = ttk.Button(
        root,
        text="Calculate EMV",
        command=calculate
    )
    calculate_button.pack(pady=15)


    # Sensitivity analysis button
    def show_graphs():
        try:
            values = [float(entry.get()) for entry in entries]

            # Validate inputs before graphing
            farmout_emv(*values)

            plot_sensitivity(values)

        except ValueError as error:
            messagebox.showerror(
                "Invalid Input",
                str(error)
            )

    graph_button = ttk.Button(
        root,
        text="View Sensitivity Graphs",
        command=show_graphs
    )
    graph_button.pack(pady=5)


    # Reset all inputs to their original default values
    def reset_inputs():
        for entry, (_, default) in zip(entries, parameters):
            entry.delete(0, tk.END)
            entry.insert(0, default)

        results_label.config(
            text="Enter parameters and click Calculate EMV."
        )

    reset_button = ttk.Button(
        root,
        text="Reset Inputs",
        command=reset_inputs
    )
    reset_button.pack(pady=5)

    # Export economic inputs and results to CSV
    def export_results():
        try:
            values = [float(entry.get()) for entry in entries]
            results = farmout_emv(*values)

            filename = filedialog.asksaveasfilename(
                title="Save Farmout Analysis",
                defaultextension=".csv",
                filetypes=[("CSV Files", "*.csv")],
                initialfile="farmout_results.csv"
            )

            if not filename:
                return

            with open(filename, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)

                writer.writerow(["FARMOUT ECONOMIC ANALYSIS"])
                writer.writerow([])
                writer.writerow(["INPUT PARAMETERS", "VALUE"])

                for (label, _), value in zip(parameters, values):
                    writer.writerow([label, value])

                writer.writerow([])
                writer.writerow(["ECONOMIC RESULTS", "VALUE ($MM)"])

                for name, value in results.items():
                    writer.writerow([name, value])

            messagebox.showinfo(
                "Export Successful",
                "Results saved successfully!"
            )

        except ValueError as error:
            messagebox.showerror("Invalid Input", str(error))
        except OSError as error:
            messagebox.showerror("File Error", str(error))

    export_button = ttk.Button(
        root,
        text="Export Results to CSV",
        command=export_results
    )
    export_button.pack(pady=5)


    root.mainloop()


# -----------------------------------------
# FARMOUT SENSITIVITY ANALYSIS
# -----------------------------------------

def plot_sensitivity(values):
    """
    Plot how farmout EMV changes when one input varies.

    All other parameters remain at their entered values.
    Monetary values are in millions of dollars.
    """

    parameters = [
        ("Probability of Success", 0, [i / 100 for i in range(101)]),
        ("Carry Fraction", 5, [i / 100 for i in range(101)]),
        ("Base Drilling Cost ($MM)", 2,
         [values[2] * i / 100 for i in range(50, 151)])
    ]

    for title, index, x_values in parameters:

        farmor_values = []
        farmee_values = []
        no_farmout_values = []

        for x in x_values:
            test_values = values.copy()
            test_values[index] = x

            results = farmout_emv(*test_values)

            farmor_values.append(results["farmor_emv"])
            farmee_values.append(results["farmee_emv"])
            no_farmout_values.append(results["no_farmout_emv"])

        plt.figure(figsize=(8, 5))

        plt.plot(
            x_values,
            farmor_values,
            label="Farmor EMV",
            linewidth=2
        )

        plt.plot(
            x_values,
            farmee_values,
            label="Farmee EMV",
            linewidth=2
        )

        plt.plot(
            x_values,
            no_farmout_values,
            label="No Farmout EMV",
            linestyle="--",
            linewidth=2
        )

        plt.axhline(0, color="gray", linewidth=0.8)

        plt.xlabel(title)
        plt.ylabel("Expected Monetary Value ($MM)")
        plt.title(f"Farmout Sensitivity: {title}")

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    launch_app()
