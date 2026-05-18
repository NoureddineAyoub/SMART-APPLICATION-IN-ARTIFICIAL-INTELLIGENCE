"""
Smart Application in Artificial Intelligence and Machine Learning
Student  : AYOUB NOUREDDINE
Professor: Dr. EL MKHALET MOUNA
School   : EMSI
"""

import json
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from sklearn.cluster import KMeans, DBSCAN
from sklearn.datasets import make_blobs, make_classification, make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    silhouette_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ── helpers ────────────────────────────────────────────────────────────────────

def resource_path(relative_path: str) -> str:
    """Return the correct path whether running from Python or PyInstaller .exe."""
    try:
        base_path = sys._MEIPASS  # type: ignore[attr-defined]
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def load_config() -> dict:
    default = {
        "student_name": "AYOUB NOUREDDINE",
        "teacher_name": "Dr. EL MKHALET MOUNA",
        "school_name": "EMSI",
        "app_title": "Smart Application in Artificial Intelligence and Machine Learning",
    }
    cfg_path = resource_path("config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                default.update(json.load(f))
        except Exception:
            pass
    return default


# ── colour palette ─────────────────────────────────────────────────────────────
BG        = "#0D1117"
PANEL_BG  = "#161B22"
ACCENT    = "#238636"
ACCENT2   = "#1F6FEB"
TEXT_MAIN = "#E6EDF3"
TEXT_SUB  = "#8B949E"
BORDER    = "#30363D"
TAB_ACT   = "#21262D"


# ── reusable widgets ───────────────────────────────────────────────────────────

class PlotFrame(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg=BG)
        self.canvas = None

    def show_figure(self, fig: Figure):
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        fig.patch.set_facecolor(PANEL_BG)
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)


class ControlPanel(tk.Frame):
    def __init__(self, master, title: str):
        super().__init__(master, bg=PANEL_BG, padx=12, pady=12)
        tk.Label(self, text=title, font=("Segoe UI", 13, "bold"),
                 fg=ACCENT2, bg=PANEL_BG).pack(anchor="w", pady=(0, 8))
        self.entries: dict[str, tk.Entry] = {}

    def add_entry(self, label: str, key: str, default: str):
        frm = tk.Frame(self, bg=PANEL_BG)
        frm.pack(fill="x", pady=3)
        tk.Label(frm, text=label, fg=TEXT_SUB, bg=PANEL_BG,
                 font=("Segoe UI", 9)).pack(anchor="w")
        e = tk.Entry(frm, bg=TAB_ACT, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
                     relief="flat", font=("Segoe UI", 10))
        e.insert(0, default)
        e.pack(fill="x", ipady=4)
        self.entries[key] = e
        return e

    def get_float(self, key: str) -> float:
        return float(self.entries[key].get().replace(",", "."))

    def get_int(self, key: str) -> int:
        return int(float(self.entries[key].get().replace(",", ".")))

    def add_button(self, text: str, cmd) -> tk.Button:
        btn = tk.Button(self, text=text, command=cmd,
                        bg=ACCENT, fg="white", activebackground="#2EA043",
                        relief="flat", font=("Segoe UI", 10, "bold"),
                        cursor="hand2", pady=6)
        btn.pack(fill="x", pady=(10, 2))
        return btn

    def add_result_box(self, height: int = 14) -> tk.Text:
        box = tk.Text(self, height=height, width=36,
                      bg=TAB_ACT, fg=TEXT_MAIN, font=("Consolas", 9),
                      relief="flat", state="normal")
        box.pack(fill="x", pady=6)
        return box


# ── main application ───────────────────────────────────────────────────────────

class SmartAIApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.title(self.cfg["app_title"])
        self.geometry("1360x820")
        self.minsize(1100, 680)
        self.configure(bg=BG)

        # ── global ttk style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=PANEL_BG, foreground=TEXT_SUB,
                        font=("Segoe UI", 10, "bold"), padding=[14, 7])
        style.map("TNotebook.Tab",
                  background=[("selected", TAB_ACT)],
                  foreground=[("selected", TEXT_MAIN)])
        style.configure("TFrame", background=BG)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.nb = nb

        self._build_home()
        self._build_linear_regression()
        self._build_ridge_regression()
        self._build_clustering()
        self._build_dbscan()
        self._build_random_forest()
        self._build_gradient_boosting()
        self._build_svm()
        self._build_knn()
        self._build_naive_bayes()
        self._build_logistic_regression()
        self._build_pca()
        self._build_timeseries()
        self._build_neural_network()
        self._build_cross_validation()

    # ── layout helpers ─────────────────────────────────────────────────────────

    def _split_tab(self, title: str):
        tab = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab, text=title)
        tab.columnconfigure(0, weight=0)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)
        left = tk.Frame(tab, bg=PANEL_BG, width=310)
        left.grid(row=0, column=0, sticky="nsw")
        left.grid_propagate(False)
        right = PlotFrame(tab)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        return tab, left, right

    @staticmethod
    def _err(exc):
        messagebox.showerror("Error", f"An error occurred:\n{exc}")

    # ── HOME ───────────────────────────────────────────────────────────────────

    def _build_home(self):
        tab = tk.Frame(self.nb, bg=PANEL_BG)
        self.nb.add(tab, text="  Home  ")

        canvas = tk.Canvas(tab, bg=PANEL_BG, highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        inner = tk.Frame(canvas, bg=PANEL_BG)
        canvas.create_window((0, 0), window=inner, anchor="nw")

        # logo
        logo_path = resource_path("assets/logo_emsi.png")
        if os.path.exists(logo_path):
            try:
                img = Image.open(logo_path)
                img.thumbnail((200, 140))
                self._logo = ImageTk.PhotoImage(img)
                tk.Label(inner, image=self._logo, bg=PANEL_BG).pack(pady=(40, 10))
            except Exception:
                tk.Label(inner, text="EMSI", fg=ACCENT2, bg=PANEL_BG,
                         font=("Segoe UI", 36, "bold")).pack(pady=(40, 10))
        else:
            tk.Label(inner, text="EMSI", fg=ACCENT2, bg=PANEL_BG,
                     font=("Segoe UI", 36, "bold")).pack(pady=(40, 10))

        tk.Label(inner,
                 text=self.cfg["app_title"],
                 fg=TEXT_MAIN, bg=PANEL_BG,
                 font=("Segoe UI", 17, "bold"),
                 wraplength=900, justify="center").pack(pady=12)

        tk.Frame(inner, bg=ACCENT2, height=2, width=600).pack(pady=4)

        info = [
            ("Professor", self.cfg["teacher_name"]),
            ("Student",   self.cfg["student_name"]),
            ("School",    self.cfg["school_name"]),
        ]
        for lbl, val in info:
            row = tk.Frame(inner, bg=PANEL_BG)
            row.pack(pady=3)
            tk.Label(row, text=f"{lbl}: ", fg=TEXT_SUB, bg=PANEL_BG,
                     font=("Segoe UI", 12)).pack(side="left")
            tk.Label(row, text=val, fg=ACCENT2, bg=PANEL_BG,
                     font=("Segoe UI", 12, "bold")).pack(side="left")

        tk.Frame(inner, bg=BORDER, height=1, width=600).pack(pady=18)

        desc = (
            "This application demonstrates 14 Machine Learning modules:\n\n"
            "  • Linear Regression       • Ridge Regression\n"
            "  • K-Means Clustering      • DBSCAN Clustering\n"
            "  • Random Forest           • Gradient Boosting\n"
            "  • Support Vector Machine  • K-Nearest Neighbours\n"
            "  • Naïve Bayes             • Logistic Regression\n"
            "  • PCA (Dim. Reduction)    • Time-Series Forecasting\n"
            "  • Neural Network          • Cross-Validation\n\n"
            "All data is generated randomly between user-defined Min and Max values."
        )
        tk.Label(inner, text=desc, fg=TEXT_MAIN, bg=PANEL_BG,
                 font=("Segoe UI", 11), justify="left").pack(pady=10, padx=40)

        badge_frame = tk.Frame(inner, bg=PANEL_BG)
        badge_frame.pack(pady=20)
        for txt in ["Developed with Python", "scikit-learn", "matplotlib", "tkinter"]:
            tk.Label(badge_frame, text=txt, fg="white", bg=ACCENT,
                     font=("Segoe UI", 9, "bold"),
                     padx=10, pady=4, relief="flat").pack(side="left", padx=5)

    # ── 1. LINEAR REGRESSION ──────────────────────────────────────────────────

    def _build_linear_regression(self):
        _, left, plot = self._split_tab("Linear Regression")
        cp = ControlPanel(left, "Linear Regression")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of points", "n", "150")
        cp.add_entry("Min X", "xmin", "0")
        cp.add_entry("Max X", "xmax", "100")
        cp.add_entry("Min Y", "ymin", "0")
        cp.add_entry("Max Y", "ymax", "200")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n")
                xmin, xmax = cp.get_float("xmin"), cp.get_float("xmax")
                ymin, ymax = cp.get_float("ymin"), cp.get_float("ymax")
                rng = np.random.default_rng()
                x = rng.uniform(xmin, xmax, n).reshape(-1, 1)
                y = 0.65 * x.ravel() + 0.35 * rng.uniform(ymin, ymax, n)
                model = LinearRegression().fit(x, y)
                y_pred = model.predict(x)
                r2 = model.score(x, y)
                a, b = model.coef_[0], model.intercept_
                mse = mean_squared_error(y, y_pred)

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.scatter(x, y, color="#58A6FF", alpha=0.7, s=30, label="Data points")
                idx = np.argsort(x.ravel())
                ax.plot(x.ravel()[idx], y_pred[idx], color="#F0883E", lw=2, label="Regression line")
                ax.set_title("Linear Regression", color=TEXT_MAIN)
                ax.set_xlabel("X", color=TEXT_SUB)
                ax.set_ylabel("Y", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN)
                ax.grid(True, alpha=0.2, color=BORDER)
                for spine in ax.spines.values():
                    spine.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Linear Regression Results ===\n")
                res.insert(tk.END, f"Equation   : y = {a:.4f}x + {b:.4f}\n")
                res.insert(tk.END, f"R² Score   : {r2:.4f}\n")
                res.insert(tk.END, f"MSE        : {mse:.4f}\n")
                res.insert(tk.END, f"RMSE       : {np.sqrt(mse):.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Generate & Analyse", run)
        run()

    # ── 2. RIDGE REGRESSION ───────────────────────────────────────────────────

    def _build_ridge_regression(self):
        _, left, plot = self._split_tab("Ridge Regression")
        cp = ControlPanel(left, "Ridge Regression")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of points", "n", "200")
        cp.add_entry("Min X", "xmin", "-5")
        cp.add_entry("Max X", "xmax", "5")
        cp.add_entry("Alpha (regularisation)", "alpha", "1.0")
        cp.add_entry("Polynomial degree", "deg", "5")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n")
                xmin, xmax = cp.get_float("xmin"), cp.get_float("xmax")
                alpha = cp.get_float("alpha")
                deg = cp.get_int("deg")
                rng = np.random.default_rng()
                x = rng.uniform(xmin, xmax, n)
                y = np.sin(x) + rng.normal(0, 0.3, n)
                from sklearn.preprocessing import PolynomialFeatures
                poly = PolynomialFeatures(deg)
                Xp = poly.fit_transform(x.reshape(-1, 1))
                model = Ridge(alpha=alpha).fit(Xp, y)
                xs = np.linspace(xmin, xmax, 300)
                ys = model.predict(poly.transform(xs.reshape(-1, 1)))
                r2 = model.score(Xp, y)
                mse = mean_squared_error(y, model.predict(Xp))

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.scatter(x, y, color="#58A6FF", alpha=0.5, s=25, label="Data (noisy)")
                ax.plot(xs, np.sin(xs), color="#3FB950", lw=1.5, linestyle="--", label="True sin(x)")
                ax.plot(xs, ys, color="#F0883E", lw=2, label=f"Ridge (α={alpha}, deg={deg})")
                ax.set_title("Ridge Regression", color=TEXT_MAIN)
                ax.set_xlabel("X", color=TEXT_SUB); ax.set_ylabel("Y", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN)
                ax.grid(True, alpha=0.2, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Ridge Regression Results ===\n")
                res.insert(tk.END, f"Alpha      : {alpha}\n")
                res.insert(tk.END, f"Poly degree: {deg}\n")
                res.insert(tk.END, f"R² Score   : {r2:.4f}\n")
                res.insert(tk.END, f"MSE        : {mse:.4f}\n")
                res.insert(tk.END, f"RMSE       : {np.sqrt(mse):.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Generate & Fit", run)
        run()

    # ── 3. K-MEANS CLUSTERING ─────────────────────────────────────────────────

    def _build_clustering(self):
        _, left, plot = self._split_tab("K-Means")
        cp = ControlPanel(left, "K-Means Clustering")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of points", "n", "350")
        cp.add_entry("Min X1", "xmin", "-10")
        cp.add_entry("Max X1", "xmax", "10")
        cp.add_entry("Min X2", "ymin", "-10")
        cp.add_entry("Max X2", "ymax", "10")
        cp.add_entry("Number of clusters K", "k", "4")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n"); k = cp.get_int("k")
                xmin, xmax = cp.get_float("xmin"), cp.get_float("xmax")
                ymin, ymax = cp.get_float("ymin"), cp.get_float("ymax")
                rng = np.random.default_rng()
                centers = np.column_stack((rng.uniform(xmin, xmax, k), rng.uniform(ymin, ymax, k)))
                X, _ = make_blobs(n_samples=n, centers=centers, cluster_std=1.4)
                model = KMeans(n_clusters=k, n_init=10, random_state=42)
                labels = model.fit_predict(X)
                sil = silhouette_score(X, labels) if k > 1 else 0

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                colors = ["#58A6FF","#F0883E","#3FB950","#FF7B72","#D2A8FF","#79C0FF"]
                for i in range(k):
                    mask = labels == i
                    ax.scatter(X[mask, 0], X[mask, 1], s=28, alpha=0.75,
                               color=colors[i % len(colors)], label=f"Cluster {i+1}")
                ax.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                           marker="X", s=200, color="white", zorder=5, label="Centroids")
                ax.set_title("K-Means Clustering", color=TEXT_MAIN)
                ax.set_xlabel("X1", color=TEXT_SUB); ax.set_ylabel("X2", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN, fontsize=8)
                ax.grid(True, alpha=0.15, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== K-Means Results ===\n")
                res.insert(tk.END, f"Clusters   : {k}\n")
                res.insert(tk.END, f"Silhouette : {sil:.4f}\n\nCentroids:\n")
                for i, c in enumerate(model.cluster_centers_, 1):
                    res.insert(tk.END, f"  C{i}: ({c[0]:.2f}, {c[1]:.2f})\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Apply K-Means", run)
        run()

    # ── 4. DBSCAN ─────────────────────────────────────────────────────────────

    def _build_dbscan(self):
        _, left, plot = self._split_tab("DBSCAN")
        cp = ControlPanel(left, "DBSCAN Clustering")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of points", "n", "300")
        cp.add_entry("Epsilon (eps)", "eps", "0.5")
        cp.add_entry("Min samples", "min_s", "5")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n")
                eps = cp.get_float("eps")
                min_s = cp.get_int("min_s")
                X, _ = make_moons(n_samples=n, noise=0.08, random_state=42)
                model = DBSCAN(eps=eps, min_samples=min_s)
                labels = model.fit_predict(X)
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                colors = ["#58A6FF","#F0883E","#3FB950","#FF7B72","#D2A8FF"]
                unique_labels = set(labels)
                for lbl in unique_labels:
                    mask = labels == lbl
                    if lbl == -1:
                        ax.scatter(X[mask, 0], X[mask, 1], c="#8B949E", s=20, marker="x", label="Noise")
                    else:
                        ax.scatter(X[mask, 0], X[mask, 1], s=28, alpha=0.8,
                                   color=colors[lbl % len(colors)], label=f"Cluster {lbl+1}")
                ax.set_title("DBSCAN Clustering", color=TEXT_MAIN)
                ax.set_xlabel("X1", color=TEXT_SUB); ax.set_ylabel("X2", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN, fontsize=8)
                ax.grid(True, alpha=0.15, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== DBSCAN Results ===\n")
                res.insert(tk.END, f"Eps         : {eps}\n")
                res.insert(tk.END, f"Min samples : {min_s}\n")
                res.insert(tk.END, f"Clusters    : {n_clusters}\n")
                res.insert(tk.END, f"Noise points: {n_noise}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Apply DBSCAN", run)
        run()

    # ── 5. RANDOM FOREST ──────────────────────────────────────────────────────

    def _build_random_forest(self):
        _, left, plot = self._split_tab("Random Forest")
        cp = ControlPanel(left, "Random Forest Classifier")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "500")
        cp.add_entry("Number of trees", "trees", "100")
        cp.add_entry("Test size %", "test", "25")
        res = cp.add_result_box(16)

        def run():
            try:
                n = cp.get_int("n"); trees = cp.get_int("trees")
                ts = cp.get_float("test") / 100
                X, y = make_classification(n_samples=n, n_features=6, n_informative=4,
                                           n_redundant=0, n_classes=3, random_state=42)
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
                model = RandomForestClassifier(n_estimators=trees, random_state=42)
                model.fit(Xtr, ytr); yp = model.predict(Xte)
                acc = accuracy_score(yte, yp)
                prec = precision_score(yte, yp, average="macro", zero_division=0)
                rec = recall_score(yte, yp, average="macro", zero_division=0)
                f1 = f1_score(yte, yp, average="macro", zero_division=0)
                cm = confusion_matrix(yte, yp)
                fi = model.feature_importances_

                fig = Figure(figsize=(9, 5), dpi=100)
                ax1 = fig.add_subplot(121)
                ax1.set_facecolor("#0D1117")
                feat_names = [f"X{i+1}" for i in range(len(fi))]
                bars = ax1.bar(feat_names, fi, color="#58A6FF")
                ax1.set_title("Feature Importances", color=TEXT_MAIN)
                ax1.set_ylabel("Importance", color=TEXT_SUB)
                ax1.tick_params(colors=TEXT_SUB)
                ax1.grid(True, axis="y", alpha=0.2, color=BORDER)
                for sp in ax1.spines.values(): sp.set_edgecolor(BORDER)

                ax2 = fig.add_subplot(122)
                ax2.set_facecolor("#0D1117")
                im = ax2.imshow(cm, cmap="Blues")
                ax2.set_title("Confusion Matrix", color=TEXT_MAIN)
                ax2.set_xlabel("Predicted", color=TEXT_SUB)
                ax2.set_ylabel("Actual", color=TEXT_SUB)
                ax2.tick_params(colors=TEXT_SUB)
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color="white")
                fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Random Forest Results ===\n")
                res.insert(tk.END, f"Accuracy   : {acc:.4f}\n")
                res.insert(tk.END, f"Precision  : {prec:.4f}\n")
                res.insert(tk.END, f"Recall     : {rec:.4f}\n")
                res.insert(tk.END, f"F1 Score   : {f1:.4f}\n\nFeature Importances:\n")
                for i, imp in enumerate(fi, 1):
                    res.insert(tk.END, f"  X{i}: {imp:.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Train Model", run)
        run()

    # ── 6. GRADIENT BOOSTING ──────────────────────────────────────────────────

    def _build_gradient_boosting(self):
        _, left, plot = self._split_tab("Gradient Boosting")
        cp = ControlPanel(left, "Gradient Boosting")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "400")
        cp.add_entry("Number of estimators", "est", "100")
        cp.add_entry("Learning rate", "lr", "0.1")
        cp.add_entry("Test size %", "test", "25")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n"); est = cp.get_int("est")
                lr = cp.get_float("lr"); ts = cp.get_float("test") / 100
                X, y = make_classification(n_samples=n, n_features=5, n_informative=3,
                                           n_redundant=0, n_classes=2, random_state=7)
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
                model = GradientBoostingClassifier(n_estimators=est, learning_rate=lr, random_state=42)
                model.fit(Xtr, ytr); yp = model.predict(Xte)
                acc = accuracy_score(yte, yp)
                f1 = f1_score(yte, yp, zero_division=0)

                # Learning curve
                train_scores = []
                for i, pred in enumerate(model.staged_predict(Xte)):
                    train_scores.append(accuracy_score(yte, pred))

                fig = Figure(figsize=(9, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.plot(range(1, est + 1), train_scores, color="#58A6FF", lw=2, label="Test accuracy")
                ax.set_title("Gradient Boosting — Learning Curve", color=TEXT_MAIN)
                ax.set_xlabel("Number of trees", color=TEXT_SUB)
                ax.set_ylabel("Accuracy", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN)
                ax.grid(True, alpha=0.2, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Gradient Boosting Results ===\n")
                res.insert(tk.END, f"Estimators  : {est}\n")
                res.insert(tk.END, f"Learning rate: {lr}\n")
                res.insert(tk.END, f"Accuracy    : {acc:.4f}\n")
                res.insert(tk.END, f"F1 Score    : {f1:.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Train Model", run)
        run()

    # ── 7. SVM ────────────────────────────────────────────────────────────────

    def _build_svm(self):
        _, left, plot = self._split_tab("SVM")
        cp = ControlPanel(left, "Support Vector Machine")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "300")
        cp.add_entry("Kernel (linear/rbf/poly)", "kernel", "rbf")
        cp.add_entry("C parameter", "C", "1.0")
        cp.add_entry("Test size %", "test", "25")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n"); kernel = cp.entries["kernel"].get()
                C = cp.get_float("C"); ts = cp.get_float("test") / 100
                X, y = make_moons(n_samples=n, noise=0.15, random_state=42)
                scaler = StandardScaler()
                X = scaler.fit_transform(X)
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
                model = SVC(kernel=kernel, C=C, gamma="scale")
                model.fit(Xtr, ytr); yp = model.predict(Xte)
                acc = accuracy_score(yte, yp)
                f1 = f1_score(yte, yp, zero_division=0)

                # decision boundary
                h = 0.02
                x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
                y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
                xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                     np.arange(y_min, y_max, h))
                Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
                Z = Z.reshape(xx.shape)

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
                ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=25, edgecolors="k", lw=0.3)
                ax.set_title(f"SVM Decision Boundary (kernel={kernel})", color=TEXT_MAIN)
                ax.set_xlabel("X1", color=TEXT_SUB); ax.set_ylabel("X2", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.grid(True, alpha=0.15, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== SVM Results ===\n")
                res.insert(tk.END, f"Kernel     : {kernel}\n")
                res.insert(tk.END, f"C param    : {C}\n")
                res.insert(tk.END, f"Accuracy   : {acc:.4f}\n")
                res.insert(tk.END, f"F1 Score   : {f1:.4f}\n")
                res.insert(tk.END, f"Support vec: {model.n_support_.sum()}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Train SVM", run)
        run()

    # ── 8. KNN ────────────────────────────────────────────────────────────────

    def _build_knn(self):
        _, left, plot = self._split_tab("KNN")
        cp = ControlPanel(left, "K-Nearest Neighbours")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "300")
        cp.add_entry("Number of neighbours K", "k", "5")
        cp.add_entry("Test size %", "test", "25")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n"); k = cp.get_int("k")
                ts = cp.get_float("test") / 100
                X, y = make_moons(n_samples=n, noise=0.18, random_state=42)
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
                model = KNeighborsClassifier(n_neighbors=k)
                model.fit(Xtr, ytr); yp = model.predict(Xte)
                acc = accuracy_score(yte, yp)
                f1 = f1_score(yte, yp, zero_division=0)

                h = 0.02
                x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
                y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
                xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                     np.arange(y_min, y_max, h))
                Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
                ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=25, edgecolors="k", lw=0.3)
                ax.set_title(f"KNN Decision Boundary (K={k})", color=TEXT_MAIN)
                ax.set_xlabel("X1", color=TEXT_SUB); ax.set_ylabel("X2", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.grid(True, alpha=0.15, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== KNN Results ===\n")
                res.insert(tk.END, f"K          : {k}\n")
                res.insert(tk.END, f"Accuracy   : {acc:.4f}\n")
                res.insert(tk.END, f"F1 Score   : {f1:.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Classify", run)
        run()

    # ── 9. NAIVE BAYES ────────────────────────────────────────────────────────

    def _build_naive_bayes(self):
        _, left, plot = self._split_tab("Naïve Bayes")
        cp = ControlPanel(left, "Gaussian Naïve Bayes")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "400")
        cp.add_entry("Number of classes", "c", "3")
        cp.add_entry("Test size %", "test", "25")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n"); c = cp.get_int("c")
                ts = cp.get_float("test") / 100
                X, y = make_classification(n_samples=n, n_features=2, n_informative=2,
                                           n_redundant=0, n_classes=c,
                                           n_clusters_per_class=1, random_state=42)
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
                model = GaussianNB()
                model.fit(Xtr, ytr); yp = model.predict(Xte)
                acc = accuracy_score(yte, yp)
                f1 = f1_score(yte, yp, average="macro", zero_division=0)
                cm = confusion_matrix(yte, yp)

                h = 0.05
                x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
                y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
                xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                     np.arange(y_min, y_max, h))
                Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

                fig = Figure(figsize=(9, 5), dpi=100)
                ax1 = fig.add_subplot(121)
                ax1.set_facecolor("#0D1117")
                ax1.contourf(xx, yy, Z, alpha=0.3, cmap="tab10")
                ax1.scatter(X[:, 0], X[:, 1], c=y, cmap="tab10", s=25, edgecolors="k", lw=0.3)
                ax1.set_title("Naïve Bayes Boundaries", color=TEXT_MAIN)
                ax1.tick_params(colors=TEXT_SUB)
                for sp in ax1.spines.values(): sp.set_edgecolor(BORDER)

                ax2 = fig.add_subplot(122)
                ax2.set_facecolor("#0D1117")
                im = ax2.imshow(cm, cmap="Blues")
                ax2.set_title("Confusion Matrix", color=TEXT_MAIN)
                ax2.set_xlabel("Predicted", color=TEXT_SUB)
                ax2.set_ylabel("Actual", color=TEXT_SUB)
                ax2.tick_params(colors=TEXT_SUB)
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color="white")
                fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Naïve Bayes Results ===\n")
                res.insert(tk.END, f"Classes    : {c}\n")
                res.insert(tk.END, f"Accuracy   : {acc:.4f}\n")
                res.insert(tk.END, f"F1 Score   : {f1:.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Train Classifier", run)
        run()

    # ── 10. LOGISTIC REGRESSION ───────────────────────────────────────────────

    def _build_logistic_regression(self):
        _, left, plot = self._split_tab("Logistic Reg.")
        cp = ControlPanel(left, "Logistic Regression")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "400")
        cp.add_entry("Test size %", "test", "25")
        res = cp.add_result_box(14)

        def run():
            try:
                n = cp.get_int("n"); ts = cp.get_float("test") / 100
                X, y = make_classification(n_samples=n, n_features=2, n_informative=2,
                                           n_redundant=0, n_classes=2, random_state=99)
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
                model = LogisticRegression(max_iter=500)
                model.fit(Xtr, ytr); yp = model.predict(Xte)
                acc = accuracy_score(yte, yp)
                f1 = f1_score(yte, yp, zero_division=0)
                proba = model.predict_proba(Xte)[:, 1]
                fpr, tpr, _ = roc_curve(yte, proba)
                roc_auc = auc(fpr, tpr)

                fig = Figure(figsize=(9, 5), dpi=100)
                ax1 = fig.add_subplot(121)
                ax1.set_facecolor("#0D1117")
                h = 0.05
                x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
                y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
                xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                     np.arange(y_min, y_max, h))
                Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
                ax1.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
                ax1.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=25, edgecolors="k", lw=0.3)
                ax1.set_title("Decision Boundary", color=TEXT_MAIN)
                ax1.tick_params(colors=TEXT_SUB)
                for sp in ax1.spines.values(): sp.set_edgecolor(BORDER)

                ax2 = fig.add_subplot(122)
                ax2.set_facecolor("#0D1117")
                ax2.plot(fpr, tpr, color="#58A6FF", lw=2, label=f"ROC (AUC={roc_auc:.3f})")
                ax2.plot([0, 1], [0, 1], "k--", lw=1, color=TEXT_SUB)
                ax2.set_title("ROC Curve", color=TEXT_MAIN)
                ax2.set_xlabel("False Positive Rate", color=TEXT_SUB)
                ax2.set_ylabel("True Positive Rate", color=TEXT_SUB)
                ax2.tick_params(colors=TEXT_SUB)
                ax2.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN)
                ax2.grid(True, alpha=0.2, color=BORDER)
                for sp in ax2.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Logistic Regression ===\n")
                res.insert(tk.END, f"Accuracy   : {acc:.4f}\n")
                res.insert(tk.END, f"F1 Score   : {f1:.4f}\n")
                res.insert(tk.END, f"ROC AUC    : {roc_auc:.4f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Classify", run)
        run()

    # ── 11. PCA ───────────────────────────────────────────────────────────────

    def _build_pca(self):
        _, left, plot = self._split_tab("PCA")
        cp = ControlPanel(left, "PCA – Dimensionality Reduction")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "300")
        cp.add_entry("Original features", "feat", "8")
        cp.add_entry("PCA components", "comp", "2")
        res = cp.add_result_box(14)

        def run():
            try:
                n = cp.get_int("n"); feat = cp.get_int("feat"); comp = cp.get_int("comp")
                X, y = make_classification(n_samples=n, n_features=feat,
                                           n_informative=max(2, feat // 2),
                                           n_redundant=0, n_classes=3, random_state=42)
                scaler = StandardScaler()
                Xs = scaler.fit_transform(X)
                pca = PCA(n_components=comp)
                Xr = pca.fit_transform(Xs)
                ev = pca.explained_variance_ratio_

                fig = Figure(figsize=(9, 5), dpi=100)
                ax1 = fig.add_subplot(121)
                ax1.set_facecolor("#0D1117")
                scatter = ax1.scatter(Xr[:, 0], Xr[:, 1] if comp >= 2 else np.zeros(n),
                                      c=y, cmap="tab10", s=25, alpha=0.8)
                ax1.set_title("PCA Projection (2D)", color=TEXT_MAIN)
                ax1.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)", color=TEXT_SUB)
                ax1.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)" if comp >= 2 else "0", color=TEXT_SUB)
                ax1.tick_params(colors=TEXT_SUB)
                ax1.grid(True, alpha=0.15, color=BORDER)
                for sp in ax1.spines.values(): sp.set_edgecolor(BORDER)

                ax2 = fig.add_subplot(122)
                ax2.set_facecolor("#0D1117")
                ax2.bar([f"PC{i+1}" for i in range(len(ev))], ev * 100, color="#58A6FF")
                ax2.plot([f"PC{i+1}" for i in range(len(ev))], np.cumsum(ev) * 100,
                         color="#F0883E", marker="o", lw=2, label="Cumulative")
                ax2.set_title("Explained Variance", color=TEXT_MAIN)
                ax2.set_ylabel("%", color=TEXT_SUB)
                ax2.tick_params(colors=TEXT_SUB)
                ax2.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN)
                ax2.grid(True, axis="y", alpha=0.2, color=BORDER)
                for sp in ax2.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== PCA Results ===\n")
                res.insert(tk.END, f"Original features : {feat}\n")
                res.insert(tk.END, f"Components kept   : {comp}\n")
                res.insert(tk.END, f"Variance explained:\n")
                for i, v in enumerate(ev, 1):
                    res.insert(tk.END, f"  PC{i}: {v*100:.2f}%\n")
                res.insert(tk.END, f"Total             : {ev.sum()*100:.2f}%\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Apply PCA", run)
        run()

    # ── 12. TIME SERIES ───────────────────────────────────────────────────────

    def _build_timeseries(self):
        _, left, plot = self._split_tab("Time Series")
        cp = ControlPanel(left, "Time-Series Forecasting")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of periods", "n", "200")
        cp.add_entry("Min value", "vmin", "10")
        cp.add_entry("Max value", "vmax", "100")
        cp.add_entry("Future predictions", "fut", "30")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n"); vmin = cp.get_float("vmin")
                vmax = cp.get_float("vmax"); fut = cp.get_int("fut")
                rng = np.random.default_rng()
                t = np.arange(n)
                trend = np.linspace(vmin, vmax, n)
                seasonal = (vmax - vmin) * 0.12 * np.sin(t / 8)
                noise = rng.normal(0, (vmax - vmin) * 0.04, n)
                values = trend + seasonal + noise

                model = LinearRegression()
                model.fit(t.reshape(-1, 1), values)
                fitted = model.predict(t.reshape(-1, 1))
                fut_t = np.arange(n, n + fut)
                fut_v = model.predict(fut_t.reshape(-1, 1))
                rmse = np.sqrt(mean_squared_error(values, fitted))

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.plot(t, values, color="#58A6FF", lw=1.5, alpha=0.9, label="Time series")
                ax.plot(t, fitted, color="#3FB950", lw=2, linestyle="--", label="Trend")
                ax.plot(fut_t, fut_v, color="#F0883E", lw=2, label=f"Forecast ({fut} steps)")
                ax.axvline(n - 1, color=TEXT_SUB, linestyle=":", alpha=0.6)
                ax.fill_between(fut_t, fut_v - rmse, fut_v + rmse,
                                alpha=0.15, color="#F0883E", label="±RMSE band")
                ax.set_title("Time-Series Analysis & Forecast", color=TEXT_MAIN)
                ax.set_xlabel("Time", color=TEXT_SUB); ax.set_ylabel("Value", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN, fontsize=8)
                ax.grid(True, alpha=0.15, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Time-Series Results ===\n")
                res.insert(tk.END, f"Periods analysed: {n}\n")
                res.insert(tk.END, f"Future forecast : {fut}\n")
                res.insert(tk.END, f"RMSE            : {rmse:.4f}\n")
                res.insert(tk.END, f"Slope           : {model.coef_[0]:.4f} per period\n")
                res.insert(tk.END, f"First forecast  : {fut_v[0]:.2f}\n")
                res.insert(tk.END, f"Last forecast   : {fut_v[-1]:.2f}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Forecast", run)
        run()

    # ── 13. NEURAL NETWORK ────────────────────────────────────────────────────

    def _build_neural_network(self):
        _, left, plot = self._split_tab("Neural Network")
        cp = ControlPanel(left, "Multi-Layer Perceptron")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "300")
        cp.add_entry("Min X", "xmin", "-6")
        cp.add_entry("Max X", "xmax", "6")
        cp.add_entry("Hidden neurons", "neurons", "30")
        cp.add_entry("Max iterations", "iter", "1000")
        res = cp.add_result_box(12)

        def run():
            try:
                n = cp.get_int("n")
                xmin, xmax = cp.get_float("xmin"), cp.get_float("xmax")
                neurons = cp.get_int("neurons"); max_iter = cp.get_int("iter")
                rng = np.random.default_rng()
                x = rng.uniform(xmin, xmax, n).reshape(-1, 1)
                y = np.sin(x.ravel()) * 15 + 0.5 * x.ravel() ** 2 + rng.normal(0, 1.5, n)
                Xtr, Xte, ytr, yte = train_test_split(x, y, test_size=0.25, random_state=42)
                model = MLPRegressor(hidden_layer_sizes=(neurons, neurons // 2),
                                     max_iter=max_iter, random_state=42,
                                     early_stopping=True, validation_fraction=0.1)
                model.fit(Xtr, ytr)
                yp = model.predict(Xte)
                rmse = np.sqrt(mean_squared_error(yte, yp))
                r2 = model.score(Xte, yte)
                xs = np.linspace(xmin, xmax, 400).reshape(-1, 1)
                ys = model.predict(xs)

                fig = Figure(figsize=(8, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                ax.scatter(x, y, color="#58A6FF", alpha=0.5, s=20, label="Data")
                ax.plot(xs, ys, color="#F0883E", lw=2.5, label="Neural Network prediction")
                ax.set_title("Neural Network — Non-linear Regression", color=TEXT_MAIN)
                ax.set_xlabel("X", color=TEXT_SUB); ax.set_ylabel("Y", color=TEXT_SUB)
                ax.tick_params(colors=TEXT_SUB)
                ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_MAIN)
                ax.grid(True, alpha=0.15, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, "=== Neural Network Results ===\n")
                res.insert(tk.END, f"Architecture : ({neurons}, {neurons//2})\n")
                res.insert(tk.END, f"Iterations   : {max_iter}\n")
                res.insert(tk.END, f"R² Score     : {r2:.4f}\n")
                res.insert(tk.END, f"RMSE         : {rmse:.4f}\n")
                res.insert(tk.END, f"Actual iter  : {model.n_iter_}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Train Network", run)
        run()

    # ── 14. CROSS-VALIDATION ──────────────────────────────────────────────────

    def _build_cross_validation(self):
        _, left, plot = self._split_tab("Cross-Validation")
        cp = ControlPanel(left, "Cross-Validation Comparison")
        cp.pack(fill="both", expand=True)
        cp.add_entry("Number of samples", "n", "500")
        cp.add_entry("Number of folds", "folds", "5")
        res = cp.add_result_box(18)

        def run():
            try:
                n = cp.get_int("n"); folds = cp.get_int("folds")
                X, y = make_classification(n_samples=n, n_features=6, n_informative=4,
                                           n_redundant=0, n_classes=3, random_state=7)
                models = {
                    "Random Forest":     RandomForestClassifier(n_estimators=80, random_state=42),
                    "Grad. Boosting":    GradientBoostingClassifier(n_estimators=80, random_state=42),
                    "Neural Net (MLP)":  MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=42),
                    "SVM (RBF)":         SVC(kernel="rbf", gamma="scale"),
                    "KNN (k=5)":         KNeighborsClassifier(n_neighbors=5),
                    "Naïve Bayes":       GaussianNB(),
                    "Decision Tree":     DecisionTreeClassifier(random_state=42),
                    "Logistic Reg.":     LogisticRegression(max_iter=300),
                }
                all_scores = {}
                means = []
                for name, m in models.items():
                    scores = cross_val_score(m, X, y, cv=folds, scoring="accuracy")
                    all_scores[name] = scores
                    means.append(scores.mean())

                best_idx = int(np.argmax(means))
                best = list(models.keys())[best_idx]

                fig = Figure(figsize=(9, 5), dpi=100)
                ax = fig.add_subplot(111)
                ax.set_facecolor("#0D1117")
                colors_bar = ["#238636" if i == best_idx else "#58A6FF"
                              for i in range(len(means))]
                bars = ax.bar(list(models.keys()), means, color=colors_bar)
                ax.set_ylim(0, 1.05)
                ax.set_title("Model Comparison — Cross-Validation Accuracy", color=TEXT_MAIN)
                ax.set_ylabel("Mean Accuracy", color=TEXT_SUB)
                ax.tick_params(axis="x", colors=TEXT_SUB, rotation=30)
                ax.tick_params(axis="y", colors=TEXT_SUB)
                ax.grid(True, axis="y", alpha=0.2, color=BORDER)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                for bar, val in zip(bars, means):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.01,
                            f"{val:.3f}", ha="center", va="bottom",
                            color=TEXT_MAIN, fontsize=8)
                fig.tight_layout()
                plot.show_figure(fig)

                res.delete("1.0", tk.END)
                res.insert(tk.END, f"=== Cross-Validation ({folds}-fold) ===\n\n")
                for name, scores in all_scores.items():
                    marker = " ★ BEST" if name == best else ""
                    res.insert(tk.END, f"{name}{marker}\n")
                    res.insert(tk.END, f"  Mean : {scores.mean():.4f}\n")
                    res.insert(tk.END, f"  Std  : {scores.std():.4f}\n\n")
                res.insert(tk.END, f"Best model: {best}\n")
            except Exception as exc:
                self._err(exc)

        cp.add_button("Compare All Models", run)
        run()


# ── entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = SmartAIApp()
    app.mainloop()
