# Root Finder — Numerical Methods Explorer

A modern, interactive web application designed to visualize and solve for the roots of non-linear equations. Built with **math.js** for robust expression parsing and **Chart.js** for real-time graphical analysis.

---

## 🚀 Features

* **Interactive Solvers**: Supports three core numerical algorithms:
    * **Bisection Method**: Reliable, bracketed root-finding.
    * **Newton-Raphson Method**: Fast convergence using symbolic derivatives.
    * **Secant Method**: An iterative approach that doesn't require derivatives.
* **Live Visualization**: A dynamic Cartesian coordinate system that plots your function $f(x)$ and highlights the discovered root.
* **Step-by-Step Iteration Table**: Detailed breakdown of every calculation step, including error margins and interval changes.
* **Advanced Expression Parsing**: Supports complex functions including `sin`, `cos`, `exp`, `log`, `sqrt`, and constants like `pi` and `e`.
* **Responsive UI/UX**: Dark-themed, modern interface built with CSS Grid and Glassmorphism principles, optimized for all screen sizes.

---

## 🛠️ Technology Stack

* **Frontend**: HTML5, CSS3 (Custom Properties, Flexbox, Grid)
* **Math Engine**: [math.js](https://mathjs.org/) (for symbolic differentiation and expression evaluation)
* **Charts**: [Chart.js](https://www.chartjs.org/) (Linear scaling and data visualization)
* **Typography**: Inter & JetBrains Mono via Google Fonts

---

## 📖 How to Use

1.  **Enter Function**: Type your equation in the "Function f(x)" field (e.g., `x^3 - x - 2`).
2.  **Select Method**: Choose between Bisection, Newton-Raphson, or Secant.
3.  **Set Parameters**: 
    * For **Bisection**, provide an interval $[a, b]$ where a sign change occurs.
    * For **Newton-Raphson**, provide an initial guess $x_0$.
    * For **Secant**, provide two initial guesses $x_0$ and $x_1$.
4.  **Configure Accuracy**: Set your desired tolerance $\epsilon$ (e.g., `1e-7`) and maximum iterations.
5.  **Solve**: Click **Find Root** to see the magic happen!

---

## 📐 Numerical Logic

### Bisection Method
Based on the Intermediate Value Theorem. It repeatedly bisects an interval and then selects a subinterval in which a root must lie for further processing.

### Newton-Raphson Method
Uses the formula:
$$x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}$$
The app automatically calculates the symbolic derivative $f'(x)$ for you.

### Secant Method
Uses a succession of roots of secant lines to better approximate a root of a function:
$$x_{n+1} = x_n - f(x_n) \frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}$$

---

## 💻 Installation & Setup

No installation is required. This is a "Zero-Dependency" client-side application.

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/root-finder.git
    ```
2.  Open `index.html` in any modern web browser (Chrome, Firefox, Edge, Safari).

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
