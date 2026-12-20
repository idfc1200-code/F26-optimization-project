"""Графики для результатов оптимизации.

results: словарь вида {"ISTA": ista_result, "FISTA": fista_result}.
Истории включают начальную точку, поэтому итерации начинаются с нуля.
Каждая функция возвращает (figure, axes).
"""

import matplotlib.pyplot as plt
import numpy as np

from .lasso import LASSO


def _get_axes(ax):
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _finish_plot(ax):
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax.figure, ax


def plot_convergence(results, *, f_star=None, log_scale=True, ax=None):
    """Показать F(x_k) или разность F(x_k) - f_star по итерациям.

    f_star — известный минимум или его численная оценка. На логарифмической
    шкале неположительные значения не отображаются.
    """
    ax = _get_axes(ax)
    for name, result in results.items():
        values = np.asarray(result.objective)
        if f_star is not None:
            values = values - f_star
        if log_scale:
            values = np.ma.masked_less_equal(values, 0)
        ax.plot(values, label=name)

    ax.set_yscale("log" if log_scale else "linear")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$F(x_k)$" if f_star is None else r"$F(x_k) - F_{\mathrm{ref}}$")
    ax.set_title("Objective value" if f_star is None else "Objective gap")
    return _finish_plot(ax)


def _plot_objective(ax, problem, points, grid_size):
    """Нарисовать функцию для 1D или линии уровня для 2D."""
    low, high = points.min(axis=0), points.max(axis=0)
    margin = np.maximum(0.15 * (high - low), 0.1)
    axes = [np.linspace(a - m, b + m, grid_size) for a, b, m in zip(low, high, margin)]

    if points.shape[1] == 1:
        x = axes[0]
        ax.plot(x, [problem(np.array([value])) for value in x], color="0.7", label="Objective")
    else:
        x, y = np.meshgrid(*axes)
        values = [problem(np.array([a, b])) for a, b in zip(x.flat, y.flat)]
        values = np.asarray(values).reshape(x.shape)
        ax.contour(x, y, values, levels=15, colors="0.7", linewidths=0.7)


def plot_trajectory(results, *, problem=None, x_star=None, grid_size=100, ax=None):
    """Траектории в исходном пространстве для 1D, 2D или 3D.

    problem добавляет график функции в 1D и линии уровня в 2D.
    x_star — известный оптимум или его численное приближение. Начальная точка
    отмечена кружком, последняя — крестиком, x_star — звездой.
    Для 3D при передаче ax необходимо использовать оси с projection="3d".
    """
    histories = {name: np.asarray(result.x_history) for name, result in results.items()}
    points = np.concatenate(list(histories.values()))
    dimension = points.shape[1]
    if dimension not in (1, 2, 3):
        raise ValueError("График траектории доступен только для 1, 2 или 3 координат")
    if ax is None:
        subplot_kw = {"projection": "3d"} if dimension == 3 else {}
        _, ax = plt.subplots(subplot_kw=subplot_kw)
    if dimension == 3 and not hasattr(ax, "zaxis"):
        raise ValueError("Для трёх координат нужны оси с projection='3d'")

    star = None if x_star is None else np.asarray(x_star)
    if problem is not None and dimension <= 2:
        bounds = points if star is None else np.vstack((points, star))
        _plot_objective(ax, problem, bounds, grid_size)

    if dimension == 1:
        ax.set_title("Optimization trajectories" if problem is not None else "Coordinate by iteration")
        ax.set_xlabel(r"$x$" if problem is not None else "Iteration")
        ax.set_ylabel(r"$F(x)$" if problem is not None else r"$x$")
    else:
        ax.set_title("Optimization trajectories")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
    if dimension == 3:
        ax.set_zlabel(r"$x_3$")

    for name, history in histories.items():
        if dimension == 1:
            if problem is not None:
                coordinates = (history[:, 0], [problem(point) for point in history])
            else:
                coordinates = (np.arange(len(history)), history[:, 0])
        else:
            coordinates = tuple(history.T)
        line, = ax.plot(*coordinates, marker=".", markersize=3, label=name)
        start = [axis[0] for axis in coordinates]
        end = [axis[-1] for axis in coordinates]
        ax.scatter(*start, marker="o", facecolors="none", edgecolors=line.get_color(), zorder=3)
        ax.scatter(*end, marker="x", color=line.get_color(), zorder=3)

    if star is not None:
        if dimension == 1 and problem is None:
            ax.axhline(star[0], color="black", linestyle="--", label="Reference solution")
        else:
            coordinates = (star[0], problem(star)) if dimension == 1 else tuple(star)
            ax.scatter(*coordinates, marker="*", s=100, color="black", label="Reference solution", zorder=4)
    return _finish_plot(ax)


def plot_sparsity(results, *, threshold=1e-8, ax=None):
    """Показать число координат с модулем больше threshold по итерациям."""
    ax = _get_axes(ax)
    for name, result in results.items():
        history = np.asarray(result.x_history)
        nonzero = np.count_nonzero(np.abs(history) > threshold, axis=1)
        ax.plot(nonzero, label=name)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Number of nonzero coordinates")
    ax.set_title(f"Sparsity (threshold = {threshold:g})")
    return _finish_plot(ax)


def generate_lasso_problem(
    m: int,
    n: int,
    sparsity: int,
    condition_number: float = 10.0,
    noise_std: float = 0.01,
    lam: float = 0.1,
    seed: int | None = None,
):
    """
    Generate a synthetic LASSO problem:

        min_x 0.5 * ||Ax - b||_2^2 + lam * ||x||_1

    The condition number of A is controlled via its singular values.
    """
    if not all(isinstance(v, (int, np.integer)) for v in (m, n, sparsity)):
        raise ValueError("m, n and sparsity must be integers")
    if m < n or n < 1:
        raise ValueError("Require m >= n >= 1")
    if not 0 <= sparsity <= n:
        raise ValueError("Invalid sparsity")
    if not np.isfinite(condition_number) or condition_number < 1:
        raise ValueError("condition_number must be finite and >= 1")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative")

    rng = np.random.default_rng(seed)

    # Generate orthogonal matrices
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))

    # Prescribe singular values
    singular_values = np.geomspace(
        1.0, 1.0 / condition_number, n
    )

    A = (U * singular_values) @ V.T

    # Generate sparse ground-truth vector
    x_true = np.zeros(n)
    support = rng.choice(n, size=sparsity, replace=False)
    x_true[support] = rng.standard_normal(sparsity)

    # Generate observations
    noise = noise_std * rng.standard_normal(m)
    b = A @ x_true + noise

    problem = LASSO(A, b, lam)

    return problem, x_true
