"""
Power-law analysis of the Mapping AI network.

Classes
-------
Network       — loads map-full.json, builds degree sequence and node index
PowerLawFit   — Clauset–Shalizi–Newman (2009) MLE + KS goodness-of-fit
TopConnected  — ranks and prints the highest-degree nodes
"""

import json
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import zeta  # Hurwitz zeta: zeta(a,q) = sum_{n=0}^inf (q+n)^{-a}

# ---------------------------------------------------------------------------
# Design tokens (map.html :root / src/styles/global.css)
# ---------------------------------------------------------------------------

STYLE = {
    "bg_page":   "#f0eeeb",
    "bg_panel":  "#ffffff",
    "text_1":    "#1a1a1a",
    "text_2":    "#555555",
    "text_3":    "#888888",
    "line":      "#bbbbbb",
    "accent":    "#2563eb",
    "red":       "#E31A1C",
    "xmin_rule": "#888888",
}

# Category colors matching the map (RColorBrewer Paired + role palette)
CATEGORY_COLORS: dict[str, str] = {
    # Person roles
    "Executive":       "#e74c3c",
    "Researcher":      "#3498db",
    "Investor":        "#e67e22",
    "Organizer":       "#2ecc71",
    "Journalist":      "#c0392b",
    "Cultural figure": "#fb9a99",
    "Academic":        "#f39c12",
    "Policymaker":     "#8e44ad",
    # Org categories
    "Frontier Lab":              "#E31A1C",
    "AI Safety/Alignment":       "#A6CEE3",
    "Think Tank/Policy Org":     "#1F78B4",
    "Government/Agency":         "#CAB2D6",
    "VC/Capital/Philanthropy":   "#B2DF8A",
    "Labor/Civil Society":       "#FDBF6F",
    "Ethics/Bias/Rights":        "#FF7F00",
    "Media/Journalism":          "#B15928",
    "Political Campaign/PAC":    "#FB9A99",
    "AI Infrastructure & Compute": "#6366F1",
    "AI Deployers & Platforms":  "#EC4899",
    # Resource types
    "Book":                "#6A3D9A",
    "Essay":               "#1F78B4",
    "Report":              "#CAB2D6",
    "Podcast":             "#E31A1C",
    "Video":               "#E31A1C",
    "News Article":        "#B15928",
    "Academic Paper":      "#A6CEE3",
    "Website":             "#B2DF8A",
    "Substack/Newsletter": "#FDBF6F",
}
_DEFAULT_COLOR = "#6a7080"

RC = {
    "font.family":     "Georgia",
    "text.color":      STYLE["text_1"],
    "axes.facecolor":  STYLE["bg_panel"],
    "axes.edgecolor":  STYLE["line"],
    "axes.labelcolor": STYLE["text_1"],
    "axes.titlecolor": STYLE["text_1"],
    "axes.grid":       True,
    "grid.color":      STYLE["line"],
    "grid.linewidth":  0.5,
    "grid.alpha":      0.6,
    "xtick.color":     STYLE["text_2"],
    "ytick.color":     STYLE["text_2"],
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "legend.edgecolor":  STYLE["line"],
    "figure.facecolor":  STYLE["bg_page"],
}


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class Network:
    """Loads map-full.json and computes node degrees."""

    def __init__(self, path: str = "map-full.json"):
        with open(path) as f:
            self._data = json.load(f)

        # Build name/label lookup keyed by (entity_type, id)
        self._labels: dict[tuple, str] = {}
        for p in self._data["people"]:
            self._labels[("person", p["id"])] = p["name"]
        for o in self._data["organizations"]:
            self._labels[("organization", o["id"])] = o["name"]
        for r in self._data["resources"]:
            self._labels[("resource", r["id"])] = r["name"]

        # Deduplicate edges by unordered node-ID pair (removes multi-edges where
        # the same pair is linked by more than one relationship type).
        seen_pairs: set = set()
        unique_edges: list[tuple] = []
        for rel in self._data["relationships"]:
            src = (rel["source_type"], rel["source_id"])
            tgt = (rel["target_type"], rel["target_id"])
            pair = frozenset({src, tgt})
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_edges.append((src, tgt))

        # Degree counter from deduplicated edges
        deg: Counter = Counter()
        for src, tgt in unique_edges:
            deg[src] += 1
            deg[tgt] += 1

        # Include isolated nodes
        for key in self._labels:
            if key not in deg:
                deg[key] = 0

        self.degrees: dict[tuple, int] = dict(deg)
        self.n_nodes = len(self.degrees)
        self.n_edges = len(unique_edges)

        # Category lookup: people/orgs use 'category'; resources use 'resource_type'
        self._categories: dict[tuple, str] = {}
        for p in self._data["people"]:
            self._categories[("person", p["id"])] = p.get("category") or ""
        for o in self._data["organizations"]:
            self._categories[("organization", o["id"])] = o.get("category") or ""
        for r in self._data["resources"]:
            self._categories[("resource", r["id"])] = r.get("resource_type") or r.get("category") or ""

        # Adjacency index built from deduplicated edges, with an additional
        # name-based pass to drop near-duplicate DB entries. Only trailing
        # all-caps abbreviations are stripped (e.g. "(IASEAI)") — conservative
        # enough that distinct orgs sharing a substring won't be merged.
        self._neighbours: dict[tuple, list[tuple]] = {k: [] for k in self._labels}
        for src, tgt in unique_edges:
            self._neighbours.setdefault(src, []).append(tgt)
            self._neighbours.setdefault(tgt, []).append(src)

        for node in self._neighbours:
            seen_names: set[str] = set()
            deduped: list[tuple] = []
            for nb in self._neighbours[node]:
                key = self._dedup_name(self._labels.get(nb, str(nb)))
                if key not in seen_names:
                    seen_names.add(key)
                    deduped.append(nb)
            self._neighbours[node] = deduped

    @staticmethod
    def _dedup_name(name: str) -> str:
        """Key for near-duplicate detection: strips trailing all-caps abbreviation
        in parentheses (e.g. '(IASEAI)') then lowercases. Conservative by design —
        only matches the specific pattern to avoid collapsing distinct entities."""
        return re.sub(r"\s*\([A-Z]{2,}\)\s*$", "", name).strip().lower()

    def degree_array(self) -> np.ndarray:
        return np.array(list(self.degrees.values()), dtype=int)

    def label(self, node: tuple) -> str:
        return self._labels.get(node, str(node))

    def category(self, node: tuple) -> str:
        return self._categories.get(node, "")

    def neighbours(self, node: tuple) -> list[tuple]:
        return self._neighbours.get(node, [])


# ---------------------------------------------------------------------------
# PowerLawFit
# ---------------------------------------------------------------------------

class PowerLawFit:
    """
    Clauset–Shalizi–Newman (2009) power-law fit for discrete data.

    Steps
    -----
    1. Estimate x_min by minimising the KS statistic over all candidate values.
    2. Fit gamma via MLE (eq. 3.6).
    3. Assess goodness-of-fit with a bootstrap KS p-value (sec. 4).
    """

    def __init__(self, network: Network, n_boot: int = 500, seed: int = 42):
        self.network = network
        self.n_boot = n_boot
        self._rng = np.random.default_rng(seed)

        x_all = network.degree_array()
        self._x_all = x_all
        self._x = x_all[x_all >= 1]  # exclude isolated nodes for fitting

        self.xmin: int | None = None
        self.gamma: float | None = None
        self.ks_d: float | None = None
        self.p_value: float | None = None

    # --- private helpers ----------------------------------------------------

    @staticmethod
    def _mle_gamma(x: np.ndarray, xmin: int) -> float | None:
        """Discrete MLE (CSN eq. 3.6): γ = 1 + n [Σ ln(x/(xmin-0.5))]^{-1}"""
        tail = x[x >= xmin]
        n = len(tail)
        if n < 2:
            return None
        g = 1.0 + n / np.sum(np.log(tail / (xmin - 0.5)))
        return g if g > 1.0 else None

    @staticmethod
    def _theoretical_cdf(xmin: int, gamma: float, x_vals: np.ndarray) -> np.ndarray:
        norm = zeta(gamma, xmin)
        x_max = int(x_vals.max())
        ks = np.arange(xmin, x_max + 1, dtype=float)
        cdf_vals = np.cumsum(ks ** (-gamma)) / norm
        indices = np.clip(x_vals.astype(int) - xmin, 0, len(cdf_vals) - 1)
        return cdf_vals[indices]

    @classmethod
    def _ks_stat(cls, x: np.ndarray, xmin: int, gamma: float) -> float:
        tail = np.sort(x[x >= xmin])
        n = len(tail)
        if n == 0:
            return np.inf
        empirical = np.arange(1, n + 1) / n
        theoretical = cls._theoretical_cdf(xmin, gamma, tail)
        return float(np.max(np.abs(empirical - theoretical)))

    def _find_xmin(self) -> tuple[int, float, float]:
        xmin_max = int(np.percentile(self._x, 95))
        best_D, best_xmin, best_gamma = np.inf, None, None
        for xmin in range(1, xmin_max + 1):
            if np.sum(self._x >= xmin) < 10:
                break
            g = self._mle_gamma(self._x, xmin)
            if g is None:
                continue
            D = self._ks_stat(self._x, xmin, g)
            if D < best_D:
                best_D, best_xmin, best_gamma = D, xmin, g
        return best_xmin, best_gamma, best_D

    def _sample_powerlaw(self, gamma: float, xmin: int, size: int, max_val: int = 5000) -> np.ndarray:
        norm = zeta(gamma, xmin)
        ks = np.arange(xmin, max_val + 1, dtype=float)
        pmf = ks ** (-gamma) / norm
        pmf /= pmf.sum()
        return self._rng.choice(ks.astype(int), size=size, p=pmf)

    # --- public API ---------------------------------------------------------

    def fit(self) -> "PowerLawFit":
        self.xmin, self.gamma, self.ks_d = self._find_xmin()
        print(f"Optimal  x_min = {self.xmin}")
        print(f"MLE      gamma = {self.gamma:.4f}")
        print(f"KS stat  D     = {self.ks_d:.4f}")
        return self

    def bootstrap_pvalue(self) -> "PowerLawFit":
        n_tail = int(np.sum(self._x >= self.xmin))
        n_body = len(self._x) - n_tail
        body_pool = self._x[self._x < self.xmin]

        D_synth = []
        for i in range(self.n_boot):
            syn_tail = self._sample_powerlaw(self.gamma, self.xmin, n_tail)
            if n_body > 0 and len(body_pool) > 0:
                syn = np.concatenate([syn_tail, self._rng.choice(body_pool, size=n_body, replace=True)])
            else:
                syn = syn_tail
            syn = syn[syn >= 1]

            syn_xmin_max = int(np.percentile(syn, 95)) if len(syn) > 20 else int(syn.max())
            s_best_D, s_best_xmin, s_best_g = np.inf, None, None
            for xmin_s in range(1, syn_xmin_max + 1):
                if np.sum(syn >= xmin_s) < 10:
                    break
                g_s = self._mle_gamma(syn, xmin_s)
                if g_s is None:
                    continue
                D_s = self._ks_stat(syn, xmin_s, g_s)
                if D_s < s_best_D:
                    s_best_D, s_best_xmin, s_best_g = D_s, xmin_s, g_s
            if s_best_xmin is not None:
                D_synth.append(s_best_D)

            if (i + 1) % 100 == 0:
                print(f"  bootstrap {i + 1}/{self.n_boot} ...")

        self.p_value = float(np.mean(np.array(D_synth) >= self.ks_d))
        print(f"\nBootstrap p-value (n={self.n_boot}): {self.p_value:.3f}")
        print("(p > 0.1 → power law cannot be rejected)")
        return self

    def plot(self, save_path: str = "degree_distribution.png") -> None:
        C = STYLE
        net = self.network
        x_all = self._x_all
        n_total = net.n_nodes

        k_counts = Counter(x_all)
        k_vals = sorted(k_counts)

        tail_sorted = np.sort(self._x[self._x >= self.xmin])
        n_tail_obs = len(tail_sorted)
        ccdf_empirical = 1.0 - np.arange(n_tail_obs) / n_tail_obs

        k_fit = np.arange(self.xmin, tail_sorted.max() + 1)
        norm = zeta(self.gamma, self.xmin)
        ccdf_theory = np.array([zeta(self.gamma, k) / norm for k in k_fit])

        k_nz = [k for k in k_vals if k > 0]
        pk_nz = [k_counts[k] / n_total for k in k_nz]
        n_tail = int(np.sum(self._x >= self.xmin))
        k_line = np.linspace(self.xmin, max(k_nz), 300)
        pk_line = (k_line ** (-self.gamma) / norm) * (n_tail / n_total)

        with plt.rc_context(RC):
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
            fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.13, wspace=0.32)

            fig.text(
                0.5, 0.97,
                "Mapping AI Network — Degree Distribution",
                ha="center", va="top",
                fontsize=14, color=C["text_1"], fontweight="normal",
            )
            fig.text(
                0.5, 0.90,
                f"{n_total} nodes · {net.n_edges} edges · "
                f"γ = {self.gamma:.2f} · x_min = {self.xmin} · "
                f"D = {self.ks_d:.3f} · p = {self.p_value:.3f}  "
                f"(Clauset–Shalizi–Newman 2009)",
                ha="center", va="top",
                fontsize=8.5, color=C["text_2"],
            )

            for ax in axes:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color(C["line"])
                ax.spines["bottom"].set_color(C["line"])

            # Left: P(k)
            axes[0].scatter(k_nz, pk_nz, s=28, alpha=0.75, color=C["accent"],
                            linewidths=0, label="empirical P(k)", zorder=3)
            axes[0].plot(k_line, pk_line, color=C["red"], lw=1.6, ls="--",
                         label=f"MLE fit  γ={self.gamma:.2f},  x_min={self.xmin}", zorder=4)
            axes[0].axvline(self.xmin, color=C["xmin_rule"], lw=0.8, ls=":",
                            label=f"x_min = {self.xmin}", zorder=2)
            axes[0].set_xscale("log")
            axes[0].set_yscale("log")
            axes[0].set_xlabel("k  (degree)", labelpad=6)
            axes[0].set_ylabel("P(k)", labelpad=6)
            axes[0].set_title("Degree distribution P(k)", fontsize=10, pad=8, color=C["text_2"])
            axes[0].legend()

            # Right: CCDF
            axes[1].step(tail_sorted, ccdf_empirical, color=C["accent"], lw=1.6,
                         label="empirical CCDF", zorder=3)
            axes[1].plot(k_fit, ccdf_theory, color=C["red"], lw=1.6, ls="--",
                         label=f"power-law CCDF  γ={self.gamma:.2f}", zorder=4)
            axes[1].set_xscale("log")
            axes[1].set_yscale("log")
            axes[1].set_xlabel("k  (degree)", labelpad=6)
            axes[1].set_ylabel("P(K ≥ k)", labelpad=6)
            axes[1].set_title(
                f"Complementary CDF  (k ≥ x_min={self.xmin})  ·  p = {self.p_value:.3f}",
                fontsize=10, pad=8, color=C["text_2"],
            )
            axes[1].legend()

            plt.savefig(save_path, dpi=150, facecolor=C["bg_page"])
            plt.show()
            print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# TopConnected
# ---------------------------------------------------------------------------

_CATEGORY_ALIASES = {
    "people": "person",
    "person": "person",
    "orgs": "organization",
    "organizations": "organization",
    "organization": "organization",
    "resources": "resource",
    "resource": "resource",
}


class TopConnected:
    """Ranks nodes by degree and prints the top-k."""

    def __init__(self, network: Network):
        self.network = network

    def _ranked(self, entity_type: str | None = None) -> list[tuple]:
        items = self.network.degrees.items()
        if entity_type is not None:
            items = ((node, d) for node, d in items if node[0] == entity_type)
        return sorted(items, key=lambda kv: kv[1], reverse=True)

    def _print_table(self, rows: list[tuple], title: str, n: int) -> None:
        print(f"\n{title}")
        print(f"{'Rank':<5} {'Type':<14} {'Connections':>11}  Name")
        print("-" * 65)
        for rank, ((entity_type, _), degree) in enumerate(rows[:n], start=1):
            name = self.network.label((entity_type, _))
            print(f"{rank:<5} {entity_type:<14} {degree:>11}  {name}")

    def print_top(self, n: int = 10) -> None:
        self._print_table(self._ranked(), f"Top {n} most connected nodes (all types)", n)

    def print_top_by_category(self, category: str, n: int = 10) -> None:
        entity_type = _CATEGORY_ALIASES.get(category.lower())
        if entity_type is None:
            valid = ", ".join(_CATEGORY_ALIASES)
            raise ValueError(f"Unknown category {category!r}. Valid values: {valid}")
        self._print_table(
            self._ranked(entity_type),
            f"Top {n} most connected {category} (type={entity_type})",
            n,
        )

    def export_connections(self, n: int = 10, save_path: str = "top_connections.json") -> None:
        out: dict = {}
        for section, entity_type in [("people", "person"), ("organizations", "organization")]:
            out[section] = {}
            for node, _ in self._ranked(entity_type)[:n]:
                name = self.network.label(node)
                neighbours = self.network.neighbours(node)
                out[section][name] = [
                    self.network.label(nb) for nb in neighbours
                ]
        with open(save_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved {save_path}")

    def plot_top(self, n: int = 10, save_path: str = "top_connected.png") -> None:
        panels = [
            ("person",       "Top People"),
            ("organization", "Top Organizations"),
        ]
        seg_colors = {
            "person":       "#74A7CB",
            "organization": "#FCAB60",
            "resource":     "#BC8EAE",
        }
        seg_labels = {
            "person":       "People",
            "organization": "Organizations",
            "resource":     "Resources",
        }
        seg_order = ["person", "organization", "resource"]

        with plt.rc_context({**RC, "axes.facecolor": "#F8F7F5", "figure.facecolor": "#F8F7F5"}):
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

            fig.suptitle(
                "Mapping AI Network — Top Connected Entities",
                fontsize=14, color=STYLE["text_1"], y=0.98,
            )
            fig.text(
                0.5, 0.91,
                f"top {n} by number of connections · segmented by connection type",
                ha="center", va="top",
                fontsize=8.5, color=STYLE["text_2"],
            )

            for ax, (entity_type, title) in zip(axes, panels):
                rows = self._ranked(entity_type)[:n]
                rows = list(reversed(rows))  # highest degree at top

                names = [self.network.label(node) for node, _ in rows]
                names = [nm if len(nm) <= 28 else nm[:26] + "…" for nm in names]

                # Count neighbours by type for each node
                counts: dict[str, list[int]] = {t: [] for t in seg_order}
                for node, _ in rows:
                    by_type = Counter(nb[0] for nb in self.network.neighbours(node))
                    for t in seg_order:
                        counts[t].append(by_type.get(t, 0))

                y_pos = np.arange(len(names))
                left = np.zeros(len(names))
                for t in seg_order:
                    vals = np.array(counts[t])
                    ax.barh(y_pos, vals, left=left, height=0.65,
                            color=seg_colors[t], linewidth=0,
                            label=seg_labels[t])
                    left += vals

                ax.set_yticks(y_pos)
                ax.set_yticklabels(names, fontsize=8.5)
                ax.set_xlabel("Connections", labelpad=5, fontsize=9)
                ax.set_title(title, fontsize=10, pad=8, color=STYLE["text_2"])
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_visible(False)
                ax.spines["bottom"].set_color(STYLE["line"])
                ax.tick_params(left=False)
                ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
                ax.set_axisbelow(True)
                ax.grid(visible=False)

            # Single shared legend below the panels
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=3,
                       fontsize=8.5, framealpha=0, bbox_to_anchor=(0.5, 0.0))

            fig.tight_layout(rect=[0, 0.06, 1, 0.88], pad=1.5, w_pad=4.0)
            plt.savefig(save_path, dpi=150, facecolor="#F8F7F5")
            plt.show()
            print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    net = Network("map-full.json")

    fit = PowerLawFit(net)
    fit.fit()
    fit.bootstrap_pvalue()
    fit.plot()

    tc = TopConnected(net)
    tc.print_top(10)
    tc.print_top_by_category("people")
    tc.print_top_by_category("orgs")
    tc.print_top_by_category("resources")
    tc.plot_top()
    tc.export_connections()