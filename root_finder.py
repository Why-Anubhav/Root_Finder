"""
Root Finding Application
========================
A modern Tkinter desktop application for numerically finding roots of
non-linear equations using:
  • Bisection Method
  • Newton-Raphson Method
  • Secant Method

Features:
  - Function input via string expression (parsed safely with sympy/math)
  - Matplotlib integration for real-time graph with root highlight
  - Step-by-step iteration table
  - Full error handling and user-friendly messages
  - Dark-themed, professional UI
"""

import tkinter as tk
from tkinter import ttk, messagebox
import math
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import sympy as sp

# ─────────────────────────────────────────────
# COLOUR PALETTE  (dark theme)
# ─────────────────────────────────────────────
BG_DARK    = "#0f0f1a"   # main background
BG_PANEL   = "#1a1a2e"   # panel / frame background
BG_CARD    = "#16213e"   # card / entry background
ACCENT     = "#0f3460"   # accent dark-blue
ACCENT2    = "#533483"   # accent violet
HIGHLIGHT  = "#e94560"   # highlight / root marker
TEXT_MAIN  = "#e0e0f0"   # primary text
TEXT_DIM   = "#8888aa"   # secondary / label text
TEXT_ENTRY = "#c8c8e8"   # entry text
SUCCESS    = "#00d4aa"   # success green-teal
WARNING    = "#ffd166"   # warning yellow
GRID_CLR   = "#1e1e3a"   # table row alt colour
FONT_TITLE = ("Segoe UI", 22, "bold")
FONT_HEAD  = ("Segoe UI", 13, "bold")
FONT_BODY  = ("Segoe UI", 11)
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO  = ("Consolas", 11)


# ─────────────────────────────────────────────
# NUMERICAL METHODS
# ─────────────────────────────────────────────

def parse_function(expr_str: str):
    """
    Convert a user-supplied string expression into a callable f(x).
    Supports standard math notation: x**2, sin(x), cos(x), exp(x), log(x) …
    Returns (f, f_sympy, x_sym) or raises ValueError on bad input.
    """
    x = sp.Symbol("x")
    # Replace ^ with ** for convenience
    expr_str = expr_str.replace("^", "**")
    try:
        expr = sp.sympify(expr_str, locals={"x": x, "e": sp.E, "pi": sp.pi})
    except Exception as exc:
        raise ValueError(f"Cannot parse expression: {exc}") from exc

    # Build a fast numerical function via lambdify
    f = sp.lambdify(x, expr, modules=["math", "numpy"])
    # Derivative (for Newton-Raphson)
    df_expr = sp.diff(expr, x)
    df = sp.lambdify(x, df_expr, modules=["math", "numpy"])
    return f, df, expr, df_expr, x


def bisection(f, a: float, b: float, tol: float, max_iter: int = 100):
    """
    Bisection Method.

    Parameters
    ----------
    f        : callable – f(x)
    a, b     : float    – bracket endpoints (f(a)*f(b) < 0 required)
    tol      : float    – tolerance for convergence
    max_iter : int      – maximum iterations

    Returns
    -------
    root     : float
    table    : list of dicts  [{"iter", "a", "b", "xn", "fxn", "error"}]
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            "f(a) and f(b) have the same sign.\n"
            "The interval [a, b] must bracket a root (f(a)·f(b) < 0)."
        )

    table = []
    xn_prev = None

    for i in range(1, max_iter + 1):
        xn = (a + b) / 2.0        # midpoint
        fxn = f(xn)
        error = abs(b - a) / 2.0  # half-width of interval

        row = {
            "iter":  i,
            "a":     a,
            "b":     b,
            "xn":    xn,
            "fxn":   fxn,
            "error": error,
        }
        table.append(row)

        if abs(fxn) < 1e-15 or error < tol:
            return xn, table

        # Narrow the bracket
        if fa * fxn < 0:
            b = xn
        else:
            a = xn
            fa = fxn

        xn_prev = xn

    return xn, table   # best approximation after max iterations


def newton_raphson(f, df, x0: float, tol: float, max_iter: int = 100):
    """
    Newton-Raphson Method.

    Parameters
    ----------
    f, df    : callable – f(x) and f'(x)
    x0       : float    – initial guess
    tol      : float    – convergence tolerance
    max_iter : int

    Returns
    -------
    root, table
    """
    table = []
    xn = x0

    for i in range(1, max_iter + 1):
        fxn  = f(xn)
        dfxn = df(xn)

        if abs(dfxn) < 1e-15:
            raise ZeroDivisionError(
                f"Derivative f'(x) ≈ 0 at x = {xn:.6f}.\n"
                "Newton-Raphson cannot continue. Try a different initial guess x₀."
            )

        xn_new = xn - fxn / dfxn
        error  = abs(xn_new - xn)

        row = {
            "iter":  i,
            "xn":    xn,
            "fxn":   fxn,
            "dfxn":  dfxn,
            "xn1":   xn_new,
            "error": error,
        }
        table.append(row)

        xn = xn_new
        if error < tol:
            return xn, table

    return xn, table


def secant(f, x0: float, x1: float, tol: float, max_iter: int = 100):
    """
    Secant Method.

    Parameters
    ----------
    f        : callable
    x0, x1  : float – two initial guesses
    tol      : float
    max_iter : int

    Returns
    -------
    root, table
    """
    table = []

    for i in range(1, max_iter + 1):
        fx0 = f(x0)
        fx1 = f(x1)
        denom = fx1 - fx0

        if abs(denom) < 1e-15:
            raise ZeroDivisionError(
                f"f(x1) - f(x0) ≈ 0 at iteration {i}.\n"
                "Secant method cannot continue. Try different initial guesses."
            )

        x2    = x1 - fx1 * (x1 - x0) / denom
        error = abs(x2 - x1)

        row = {
            "iter":  i,
            "x0":    x0,
            "x1":    x1,
            "fx1":   fx1,
            "x2":    x2,
            "error": error,
        }
        table.append(row)

        x0, x1 = x1, x2
        if error < tol:
            return x2, table

    return x1, table


# ─────────────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────────────

class RootFinderApp(tk.Tk):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.title("Root Finder — Numerical Methods Explorer")
        self.geometry("1280x820")
        self.minsize(1100, 720)
        self.configure(bg=BG_DARK)

        # State
        self._root_found = None
        self._iterations = []
        self._f  = None
        self._df = None

        self._build_ui()
        self._on_method_change()   # initialise visible inputs

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self):
        """Build the complete UI layout."""
        self._style()

        # ── Top banner
        banner = tk.Frame(self, bg=BG_PANEL, height=65)
        banner.pack(fill="x", side="top")
        tk.Label(
            banner, text="⟁  Root Finder",
            font=FONT_TITLE, bg=BG_PANEL, fg=TEXT_MAIN
        ).pack(side="left", padx=20, pady=10)
        tk.Label(
            banner, text="Bisection  ·  Newton-Raphson  ·  Secant",
            font=FONT_BODY, bg=BG_PANEL, fg=TEXT_DIM
        ).pack(side="left", padx=6, pady=10)

        # ── Main paned layout (left controls | right graph+table)
        main = tk.PanedWindow(
            self, orient="horizontal",
            bg=BG_DARK, sashwidth=6, sashrelief="flat"
        )
        main.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        left  = self._build_left_panel(main)
        right = self._build_right_panel(main)
        main.add(left,  minsize=320)
        main.add(right, minsize=500)
        main.paneconfig(left,  width=370)

    # ── Left control panel ───────────────────────────────────────────

    def _build_left_panel(self, parent):
        frame = tk.Frame(parent, bg=BG_PANEL, bd=0)
        self._add_section_title(frame, "⚙  Configuration")

        # ── Function input
        self._add_label(frame, "Function  f(x)")
        self.var_func = tk.StringVar(value="x**3 - x - 2")
        self._add_entry(frame, self.var_func, "e.g. x**3 - x - 2")

        # Use ^ hint label
        hint = tk.Label(
            frame,
            text="Tip: use ** for power, or ^ (auto-converted)",
            font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM
        )
        hint.pack(anchor="w", padx=18, pady=(0, 6))

        # ── Method selector
        self._add_label(frame, "Numerical Method")
        self.var_method = tk.StringVar(value="Bisection")
        method_frame = tk.Frame(frame, bg=BG_PANEL)
        method_frame.pack(fill="x", padx=14, pady=(0, 8))
        for m in ("Bisection", "Newton-Raphson", "Secant"):
            rb = tk.Radiobutton(
                method_frame, text=m, variable=self.var_method, value=m,
                command=self._on_method_change,
                bg=BG_PANEL, fg=TEXT_MAIN, selectcolor=ACCENT2,
                activebackground=BG_PANEL, activeforeground=HIGHLIGHT,
                font=FONT_BODY, indicatoron=True
            )
            rb.pack(side="left", padx=8)

        # ── Dynamic parameter area
        self.param_frame = tk.Frame(frame, bg=BG_PANEL)
        self.param_frame.pack(fill="x")

        # Bisection params (a, b)
        self.bisect_frame = tk.Frame(self.param_frame, bg=BG_PANEL)
        self._add_label(self.bisect_frame, "Interval  a  (left endpoint)")
        self.var_a = tk.StringVar(value="1")
        self._add_entry(self.bisect_frame, self.var_a, "e.g. 1")
        self._add_label(self.bisect_frame, "Interval  b  (right endpoint)")
        self.var_b = tk.StringVar(value="2")
        self._add_entry(self.bisect_frame, self.var_b, "e.g. 2")

        # Newton-Raphson params (x0)
        self.newton_frame = tk.Frame(self.param_frame, bg=BG_PANEL)
        self._add_label(self.newton_frame, "Initial Guess  x₀")
        self.var_x0 = tk.StringVar(value="1.5")
        self._add_entry(self.newton_frame, self.var_x0, "e.g. 1.5")

        # Secant params (x0, x1)
        self.secant_frame = tk.Frame(self.param_frame, bg=BG_PANEL)
        self._add_label(self.secant_frame, "Initial Guess  x₀")
        self.var_x0s = tk.StringVar(value="1")
        self._add_entry(self.secant_frame, self.var_x0s, "e.g. 1")
        self._add_label(self.secant_frame, "Initial Guess  x₁")
        self.var_x1s = tk.StringVar(value="2")
        self._add_entry(self.secant_frame, self.var_x1s, "e.g. 2")

        # ── Tolerance & max iterations
        sep = tk.Frame(frame, bg=ACCENT, height=1)
        sep.pack(fill="x", padx=14, pady=8)

        self._add_label(frame, "Tolerance  ε")
        self.var_tol = tk.StringVar(value="1e-6")
        self._add_entry(frame, self.var_tol, "e.g. 1e-6")

        self._add_label(frame, "Maximum Iterations")
        self.var_maxiter = tk.StringVar(value="100")
        self._add_entry(frame, self.var_maxiter, "e.g. 100")

        # ── Plot range
        sep2 = tk.Frame(frame, bg=ACCENT, height=1)
        sep2.pack(fill="x", padx=14, pady=8)
        self._add_label(frame, "Plot x-range")
        plot_rng = tk.Frame(frame, bg=BG_PANEL)
        plot_rng.pack(fill="x", padx=14, pady=(0, 8))
        self.var_xmin = tk.StringVar(value="-5")
        self.var_xmax = tk.StringVar(value="5")
        tk.Label(plot_rng, text="from", font=FONT_BODY, bg=BG_PANEL, fg=TEXT_DIM).pack(side="left")
        e_min = self._mini_entry(plot_rng, self.var_xmin)
        e_min.pack(side="left", padx=6)
        tk.Label(plot_rng, text="to", font=FONT_BODY, bg=BG_PANEL, fg=TEXT_DIM).pack(side="left")
        e_max = self._mini_entry(plot_rng, self.var_xmax)
        e_max.pack(side="left", padx=6)

        # ── Solve button
        btn = tk.Button(
            frame, text="  Find Root  ▶",
            command=self._solve,
            font=("Segoe UI", 12, "bold"),
            bg=HIGHLIGHT, fg="white",
            activebackground="#c73652", activeforeground="white",
            relief="flat", cursor="hand2",
            padx=20, pady=10
        )
        btn.pack(fill="x", padx=14, pady=12)

        # ── Result display
        self.result_frame = tk.Frame(frame, bg=BG_CARD, bd=0)
        self.result_frame.pack(fill="x", padx=14, pady=(0, 8))
        self.lbl_result = tk.Label(
            self.result_frame,
            text="Result will appear here…",
            font=FONT_MONO, bg=BG_CARD, fg=TEXT_DIM,
            wraplength=310, justify="left",
            padx=14, pady=10
        )
        self.lbl_result.pack(fill="x")

        # ── Reset button
        rst = tk.Button(
            frame, text="Reset",
            command=self._reset,
            font=FONT_BODY,
            bg=ACCENT, fg=TEXT_MAIN,
            activebackground=ACCENT2, activeforeground="white",
            relief="flat", cursor="hand2",
            padx=10, pady=6
        )
        rst.pack(padx=14, pady=(0, 14))

        return frame

    # ── Right panel (graph + table) ──────────────────────────────────

    def _build_right_panel(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)

        # Notebook for Graph / Table tabs
        style = ttk.Style()
        style.configure(
            "Dark.TNotebook",
            background=BG_DARK, borderwidth=0, tabmargins=[0, 0, 0, 0]
        )
        style.configure(
            "Dark.TNotebook.Tab",
            background=BG_PANEL, foreground=TEXT_DIM,
            font=FONT_HEAD, padding=[16, 6]
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", ACCENT2)],
            foreground=[("selected", "white")]
        )

        nb = ttk.Notebook(frame, style="Dark.TNotebook")
        nb.pack(fill="both", expand=True)

        graph_tab = tk.Frame(nb, bg=BG_DARK)
        table_tab = tk.Frame(nb, bg=BG_DARK)
        nb.add(graph_tab, text=" 📈  Graph ")
        nb.add(table_tab, text=" 📋  Iteration Table ")

        self._build_graph_tab(graph_tab)
        self._build_table_tab(table_tab)

        return frame

    def _build_graph_tab(self, parent):
        """Embed a Matplotlib figure into the graph tab."""
        self.fig = Figure(figsize=(7, 5), facecolor=BG_DARK)
        self.ax  = self.fig.add_subplot(111)
        self._style_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        toolbar_frame = tk.Frame(parent, bg=BG_DARK)
        toolbar_frame.pack(fill="x")
        toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        toolbar.config(background=BG_DARK)
        for child in toolbar.winfo_children():
            try:
                child.config(background=BG_DARK, foreground=TEXT_MAIN)
            except Exception:
                pass
        toolbar.update()

    def _build_table_tab(self, parent):
        """Build the iteration data table."""
        # Title bar
        bar = tk.Frame(parent, bg=BG_PANEL)
        bar.pack(fill="x", padx=6, pady=(6, 0))
        self.lbl_table_title = tk.Label(
            bar, text="Iteration Table",
            font=FONT_HEAD, bg=BG_PANEL, fg=TEXT_MAIN
        )
        self.lbl_table_title.pack(side="left", padx=10, pady=6)

        self.lbl_converged = tk.Label(
            bar, text="",
            font=FONT_BODY, bg=BG_PANEL, fg=SUCCESS
        )
        self.lbl_converged.pack(side="right", padx=10)

        # Scrollable Treeview
        table_container = tk.Frame(parent, bg=BG_DARK)
        table_container.pack(fill="both", expand=True, padx=6, pady=6)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Iter.Treeview",
            background=BG_CARD, foreground=TEXT_MAIN,
            fieldbackground=BG_CARD, borderwidth=0,
            rowheight=26, font=FONT_MONO
        )
        style.configure(
            "Iter.Treeview.Heading",
            background=ACCENT2, foreground="white",
            font=("Segoe UI", 10, "bold"), relief="flat"
        )
        style.map(
            "Iter.Treeview",
            background=[("selected", ACCENT)],
            foreground=[("selected", "white")]
        )

        # We'll build the columns dynamically on each solve
        self.tree = ttk.Treeview(
            table_container,
            style="Iter.Treeview",
            selectmode="browse",
            show="headings"
        )
        vsb = ttk.Scrollbar(table_container, orient="vertical",   command=self.tree.yview)
        hsb = ttk.Scrollbar(table_container, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        table_container.rowconfigure(0, weight=1)
        table_container.columnconfigure(0, weight=1)

    # ── Styling helpers ─────────────────────────────────────────────

    def _style(self):
        """Configure ttk styles globally."""
        style = ttk.Style(self)
        style.theme_use("clam")

    def _style_axes(self):
        """Apply the dark theme to Matplotlib axes."""
        ax = self.ax
        ax.set_facecolor(BG_CARD)
        ax.tick_params(colors=TEXT_DIM, which="both")
        ax.spines[:].set_color(ACCENT)
        ax.xaxis.label.set_color(TEXT_DIM)
        ax.yaxis.label.set_color(TEXT_DIM)
        ax.set_title("f(x)  —  Plot", color=TEXT_MAIN, fontsize=12, pad=10)
        ax.set_xlabel("x", color=TEXT_DIM)
        ax.set_ylabel("f(x)", color=TEXT_DIM)
        ax.grid(True, color=ACCENT, linestyle="--", alpha=0.4)
        self.fig.patch.set_facecolor(BG_DARK)

    def _add_section_title(self, parent, text):
        tk.Label(
            parent, text=text,
            font=FONT_HEAD, bg=BG_PANEL, fg=HIGHLIGHT
        ).pack(anchor="w", padx=14, pady=(14, 4))

    def _add_label(self, parent, text):
        tk.Label(
            parent, text=text,
            font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM
        ).pack(anchor="w", padx=18, pady=(6, 1))

    def _add_entry(self, parent, textvariable, placeholder=""):
        entry = tk.Entry(
            parent,
            textvariable=textvariable,
            font=FONT_MONO,
            bg=BG_CARD, fg=TEXT_ENTRY,
            insertbackground=TEXT_MAIN,
            relief="flat",
            bd=4,
            highlightthickness=1,
            highlightcolor=ACCENT2,
            highlightbackground=ACCENT,
        )
        entry.pack(fill="x", padx=14, pady=(0, 2))
        return entry

    def _mini_entry(self, parent, textvariable):
        return tk.Entry(
            parent,
            textvariable=textvariable,
            font=FONT_BODY,
            bg=BG_CARD, fg=TEXT_ENTRY,
            insertbackground=TEXT_MAIN,
            width=6, relief="flat", bd=3,
            highlightthickness=1,
            highlightcolor=ACCENT2,
            highlightbackground=ACCENT,
        )

    # ── Method toggling ─────────────────────────────────────────────

    def _on_method_change(self):
        """Show/hide parameter frames based on selected method."""
        method = self.var_method.get()
        self.bisect_frame.pack_forget()
        self.newton_frame.pack_forget()
        self.secant_frame.pack_forget()

        if method == "Bisection":
            self.bisect_frame.pack(fill="x")
        elif method == "Newton-Raphson":
            self.newton_frame.pack(fill="x")
        else:
            self.secant_frame.pack(fill="x")

    # ── Core solve logic ─────────────────────────────────────────────

    def _solve(self):
        """Parse inputs, run the selected method, update graph & table."""
        # 1. Parse function
        func_str = self.var_func.get().strip()
        if not func_str:
            messagebox.showerror("Input Error", "Please enter a function f(x).")
            return

        try:
            f, df, expr, df_expr, x_sym = parse_function(func_str)
        except ValueError as exc:
            messagebox.showerror("Parse Error", str(exc))
            return

        # Quick sanity check (evaluate at x=0 to catch obvious issues)
        try:
            _ = f(0.0)
        except Exception as exc:
            messagebox.showerror("Function Error", f"Error evaluating f(0): {exc}")
            return

        # 2. Parse common params
        try:
            tol      = float(self.var_tol.get())
            max_iter = int(self.var_maxiter.get())
            x_min    = float(self.var_xmin.get())
            x_max    = float(self.var_xmax.get())
        except ValueError:
            messagebox.showerror("Input Error", "Tolerance, max-iterations, and plot range must be valid numbers.")
            return

        if tol <= 0:
            messagebox.showerror("Input Error", "Tolerance ε must be positive.")
            return
        if x_min >= x_max:
            messagebox.showerror("Input Error", "Plot x-range: 'from' must be less than 'to'.")
            return

        # 3. Run the chosen method
        method = self.var_method.get()
        root   = None
        table  = []

        try:
            if method == "Bisection":
                a = float(self.var_a.get())
                b = float(self.var_b.get())
                root, table = bisection(f, a, b, tol, max_iter)

            elif method == "Newton-Raphson":
                x0 = float(self.var_x0.get())
                root, table = newton_raphson(f, df, x0, tol, max_iter)

            else:  # Secant
                x0 = float(self.var_x0s.get())
                x1 = float(self.var_x1s.get())
                root, table = secant(f, x0, x1, tol, max_iter)

        except (ValueError, ZeroDivisionError) as exc:
            messagebox.showerror("Method Error", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("Computation Error", f"An unexpected error occurred:\n{exc}")
            return

        # 4. Save state & update UI
        self._root_found  = root
        self._iterations  = table
        self._f           = f

        self._update_result_label(root, f, table, method)
        self._update_graph(f, expr, x_sym, root, x_min, x_max, method)
        self._update_table(table, method)

    def _update_result_label(self, root, f, table, method):
        """Display a concise result summary."""
        n_iter = len(table)
        last   = table[-1]
        err    = last.get("error", 0)
        froot  = f(root)
        txt = (
            f"✓  Root found:   x ≈ {root:.10f}\n"
            f"   f(root) ≈   {froot:.4e}\n"
            f"   Iterations:   {n_iter}\n"
            f"   Final Error: {err:.4e}"
        )
        self.lbl_result.config(text=txt, fg=SUCCESS)

    # ── Matplotlib graph ─────────────────────────────────────────────

    def _update_graph(self, f, expr, x_sym, root, x_min, x_max, method):
        """Re-draw the Matplotlib figure with the function and root."""
        self.ax.cla()
        self._style_axes()

        x_vals = np.linspace(x_min, x_max, 800)

        # Evaluate f safely (skip NaN / Inf)
        y_vals = []
        for xi in x_vals:
            try:
                yi = f(xi)
                y_vals.append(yi if np.isfinite(yi) else np.nan)
            except Exception:
                y_vals.append(np.nan)
        y_vals = np.array(y_vals)

        # Clip extreme values for better plot
        finite = y_vals[np.isfinite(y_vals)]
        if len(finite):
            p05, p95 = np.percentile(finite, 5), np.percentile(finite, 95)
            margin = max(abs(p95 - p05) * 0.5, 1)
            y_min_clip = p05 - margin
            y_max_clip = p95 + margin
        else:
            y_min_clip, y_max_clip = -10, 10

        # Plot f(x)
        self.ax.plot(
            x_vals, y_vals,
            color=SUCCESS, linewidth=2.2, label=f"f(x) = {sp.pretty(expr)}"
        )

        # Zero line
        self.ax.axhline(0, color=TEXT_DIM, linewidth=0.8, linestyle="--", alpha=0.5)

        # Highlight root
        root_y = f(root)
        self.ax.axvline(root, color=HIGHLIGHT, linewidth=1.4,
                        linestyle=":", alpha=0.7, label=f"root ≈ {root:.6f}")
        self.ax.scatter(
            [root], [root_y],
            color=HIGHLIGHT, zorder=5, s=120,
            edgecolors="white", linewidths=1.5,
            label=f"f(root) ≈ {root_y:.4e}"
        )
        self.ax.annotate(
            f"  x ≈ {root:.5f}",
            xy=(root, root_y),
            xytext=(root + (x_max - x_min) * 0.04, root_y + (y_max_clip - y_min_clip) * 0.06),
            color=HIGHLIGHT,
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color=HIGHLIGHT, lw=1.2),
        )

        self.ax.set_ylim(y_min_clip, y_max_clip)
        self.ax.set_title(
            f"f(x) = {func_str_short(str(expr))}  |  Method: {method}",
            color=TEXT_MAIN, fontsize=11, pad=8
        )
        self.ax.legend(
            facecolor=BG_CARD, edgecolor=ACCENT, labelcolor=TEXT_MAIN, fontsize=9
        )

        self.canvas.draw()

    # ── Iteration table ─────────────────────────────────────────────

    def _update_table(self, table, method):
        """Populate the Treeview with iteration data."""
        # Define columns per method
        if method == "Bisection":
            cols = [
                ("iter",  "Iter #",   60),
                ("a",     "a",        110),
                ("b",     "b",        110),
                ("xn",    "xₙ (mid)", 130),
                ("fxn",   "f(xₙ)",    120),
                ("error", "Error",    110),
            ]
        elif method == "Newton-Raphson":
            cols = [
                ("iter",  "Iter #",   60),
                ("xn",    "xₙ",       130),
                ("fxn",   "f(xₙ)",    120),
                ("dfxn",  "f'(xₙ)",   120),
                ("xn1",   "xₙ₊₁",    130),
                ("error", "Error",    110),
            ]
        else:  # Secant
            cols = [
                ("iter",  "Iter #",   60),
                ("x0",    "xₙ₋₁",    120),
                ("x1",    "xₙ",       120),
                ("fx1",   "f(xₙ)",    120),
                ("x2",    "xₙ₊₁",    130),
                ("error", "Error",    110),
            ]

        col_keys = [c[0] for c in cols]

        self.tree["columns"] = col_keys
        self.tree["show"]    = "headings"
        for key, header, width in cols:
            self.tree.heading(key, text=header)
            self.tree.column(key, width=width, anchor="center", minwidth=50)

        # Clear existing rows
        for row in self.tree.get_children():
            self.tree.delete(row)

        # Insert rows with alternating colours
        for idx, row in enumerate(table):
            values = []
            for key, *_ in cols:
                val = row.get(key, "")
                if isinstance(val, float):
                    val = f"{val:.8f}"
                else:
                    val = str(val)
                values.append(val)

            tag = "even" if idx % 2 == 0 else "odd"
            self.tree.insert("", "end", values=values, tags=(tag,))

        self.tree.tag_configure("even", background=BG_CARD)
        self.tree.tag_configure("odd",  background=GRID_CLR)

        # Update convergence badge
        n = len(table)
        last_err = table[-1].get("error", 0)
        self.lbl_table_title.config(text=f"Iteration Table  —  {method}")
        self.lbl_converged.config(
            text=f"✓ Converged in {n} iteration{'s' if n != 1 else ''}"
                 f"  (ε = {last_err:.2e})",
            fg=SUCCESS
        )

    # ── Reset ────────────────────────────────────────────────────────

    def _reset(self):
        """Clear results and graph."""
        self.lbl_result.config(text="Result will appear here…", fg=TEXT_DIM)
        self.lbl_converged.config(text="")
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.ax.cla()
        self._style_axes()
        self.canvas.draw()
        self._root_found = None
        self._iterations = []


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def func_str_short(s: str, max_len: int = 42) -> str:
    """Truncate long function strings for display."""
    return s if len(s) <= max_len else s[:max_len] + "…"


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = RootFinderApp()
    app.mainloop()
