"""Streamlines and fluid fronts between injection and production wells
(book Example 13.0, pp. 209-211, Eq. 13.144).

Each well is an ideal line source or sink of constant rate in a uniform,
isotropic, 2-D reservoir with single-phase incompressible flow. The particle
velocity is the sum of the radial velocities of all wells and their images:

    v = sum_i  sign_i * q_i * 5.615 / (2 pi h phi) * (r - r_i) / |r - r_i|^2

(+ for injectors, - for producers). Straight no-flow walls are made with
same-sign image wells: a vertical wall (physical side to its RIGHT), a horizontal
wall (physical side ABOVE), both (a corner), or none. Particles start on a small
circle around each injector and are tracked until they reach a producer's
capture circle. "Recovery" is the fraction of particles captured, not oil
recovery: no pressure, saturation or multiphase calculation is implied.

Numerics: forward Euler with local substeps near wells and walls, and exact
segment/circle capture. Times are numerical estimates; check them by
halving dt_days and max_step_fraction when you change the geometry.

Usage (from this folder):  python stream.py [stream_input.txt]
  stream_input.txt  case settings, one 'name = value' per line
  stream_wells.txt  wells table (named in the input file): name type x_ft y_ft rate_bpd,
                    with type I (injector) or P (producer)
Each run writes a new folder under stream_output/ with results.txt,
capture_times.txt, results.png, boundary_comparison.png (when there are walls),
an optional animation (stream_animation.gif) and copies of the input files.
The supplied inputs are the book's Example 13.0.
"""
from datetime import datetime
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402

FT3_PER_BBL = 5.615

SPEC = {
    'name': Param('case name, used in titles', 'Streamline case', kind=str),
    'wells_file': Param('wells table: name type x_ft y_ft rate_bpd', 'stream_wells.txt', kind=str),
    'thickness_ft': Param('net thickness, ft', min=1e-9),
    'porosity': Param('porosity, fraction', min=1e-9, max=1.0),
    'boundary': Param('no-flow walls: none, vertical, horizontal or corner', 'none', kind=str),
    'boundary_x_ft': Param('x of the vertical wall, ft (flow stays to its right)', 0.0),
    'boundary_y_ft': Param('y of the horizontal wall, ft (flow stays above it)', 0.0),
    'particles_per_injector': Param('particles started around each injector', 36, kind=int, min=3),
    'initial_radius_ft': Param('radius of the starting circle, ft', 1.0, min=1e-9),
    'capture_radius_ft': Param('radius of each producer capture circle, ft', 2.0, min=1e-9),
    'stop_mode': Param('capture (stop at a captured percentage) or time', 'capture', kind=str),
    'target_percent': Param('percentage of particles captured to stop at', 100.0, min=1e-9, max=100.0),
    'duration_days': Param('length of a time-mode run, days', 1000.0, min=1e-9),
    'animate': Param('yes = also save stream_animation.gif', 'no', kind=str),
    'show_plots': Param('yes = also open the plot windows', 'no', kind=str),
    'output_dir': Param('folder that receives one subfolder per run', 'stream_output', kind=str),
    # numerical settings: normally leave these alone
    'dt_days': Param('recording interval and largest time step, days', 0.05, min=1e-9),
    'max_step_fraction': Param('near-well step limit, fraction of distance to the nearest well', 0.0005, min=1e-9, max=0.1),
    'front_every_n_steps': Param('front outline every n recording steps', 100, kind=int, min=1),
    'capture_time_limit_days': Param('capture-mode safety limit, days', 5000.0, min=1e-9),
    'animation_stride': Param('animation frame every n recording steps', 100, kind=int, min=1),
    'animation_interval_ms': Param('animation frame interval, ms', 70, kind=int, min=1),
}


# ------------------------------------------------------------------ input
def yes(value):
    return str(value).strip().lower() in ('yes', 'y', 'true', '1')


def read_case(path):
    """Settings dict with s['wells'] = [{name, type, x, y, rate}, ...]."""
    path = Path(path)
    s = read_parameters(path, SPEC)
    t = read_table(path.parent / s['wells_file'], ['name', 'type', 'x_ft', 'y_ft', 'rate_bpd'], text=['name', 'type'])
    s['wells'] = [dict(name=n, type=k.upper()[:1], x=float(x), y=float(y), rate=float(q))
                  for n, k, x, y, q in zip(t['name'], t['type'], t['x_ft'], t['y_ft'], t['rate_bpd'])]
    s['boundary'] = s['boundary'].lower()
    s['stop_mode'] = s['stop_mode'].lower()
    validate(s, path)
    return s


def injectors(s):
    return [w for w in s['wells'] if w['type'] == 'I']


def producers(s):
    return [w for w in s['wells'] if w['type'] == 'P']


def active_walls(s):
    walls = []
    if s['boundary'] in ('vertical', 'corner'):
        walls.append((0, s['boundary_x_ft']))
    if s['boundary'] in ('horizontal', 'corner'):
        walls.append((1, s['boundary_y_ft']))
    return walls


def validate(s, path=Path('stream_input.txt')):
    def fail(msg):
        raise InputError(f"{Path(path).name}: {msg}")
    if s['boundary'] not in ('none', 'vertical', 'horizontal', 'corner'):
        fail("boundary must be none, vertical, horizontal or corner")
    if s['stop_mode'] not in ('capture', 'time'):
        fail("stop_mode must be capture or time")
    names = [w['name'] for w in s['wells']]
    if len(set(names)) != len(names):
        fail("well names must be different")
    for w in s['wells']:
        if w['type'] not in ('I', 'P'):
            fail(f"well {w['name']}: type must be I (injector) or P (producer)")
        if w['rate'] <= 0:
            fail(f"well {w['name']}: rate_bpd must be positive")
    if not injectors(s) or not producers(s):
        fail("the wells table needs at least one injector (I) and one producer (P)")
    for i in injectors(s):
        for p in producers(s):
            if math.hypot(i['x'] - p['x'], i['y'] - p['y']) <= s['initial_radius_ft'] + s['capture_radius_ft']:
                fail(f"move {i['name']} and {p['name']} apart: their starting and capture circles overlap")
    for axis, wall in active_walls(s):
        side, label = ('right of', 'x') if axis == 0 else ('above', 'y')
        for w in s['wells']:
            r = s['initial_radius_ft'] if w['type'] == 'I' else s['capture_radius_ft']
            if (w['x'], w['y'])[axis] - wall <= r:
                fail(f"well {w['name']} and its circle must lie entirely {side} the wall at {label} = {wall:g} ft")


# ------------------------------------------------------------------ physics
def reflected(x, y, s, producer=False):
    """The well and its images. The order keeps the book case reproducible."""
    a, b = s['boundary_x_ft'], s['boundary_y_ft']
    real, horizontal, vertical, both = (x, y), (x, 2 * b - y), (2 * a - x, y), (2 * a - x, 2 * b - y)
    if s['boundary'] == 'corner':
        return [real, vertical, horizontal, both] if producer else [real, horizontal, vertical, both]
    if s['boundary'] == 'vertical':
        return [real, vertical]
    if s['boundary'] == 'horizontal':
        return [real, horizontal]
    return [real]


def source_field(s):
    """Positions of all wells and images, their signed weights, and the common
    coefficient, so that v = coef * sum(w * (r - r_i)/|r - r_i|^2)."""
    pos, weight, images = [], [], []
    qmax = max(w['rate'] for w in s['wells'])
    for group, sign, prod in ((injectors(s), 1.0, False), (producers(s), -1.0, True)):
        for w in group:
            pts = reflected(w['x'], w['y'], s, prod)
            pos += pts
            weight += [sign * w['rate'] / qmax] * len(pts)
            images += pts[1:]
    coef = qmax * FT3_PER_BBL / (2 * np.pi * s['thickness_ft'] * s['porosity'])
    return np.asarray(pos), np.asarray(weight), coef, images


def velocity(points, s):
    """Book Eq. 13.144 summed over all wells and images; points has shape (n, 2)."""
    pos, weight, coef, _ = source_field(s)
    delta = np.asarray(points)[:, None, :] - pos[None, :, :]
    d2 = np.sum(delta * delta, axis=2)
    return coef * np.sum(delta * (weight[None, :] / d2)[:, :, None], axis=1)


def initial_particles(s):
    """Particles on a circle around each injector. Returns points and injector index."""
    n = s['particles_per_injector']
    angles = list(np.arange(n) * (360.0 / n))
    if n % 4 == 0:
        angles = [angles[n // 4]] + [a for i, a in enumerate(angles) if i != n // 4]
    else:
        angles = np.arange(n) * (360.0 / n) + 90
    ring = s['initial_radius_ft'] * np.c_[np.cos(np.radians(angles)), np.sin(np.radians(angles))]
    pts = [np.array([w['x'], w['y']]) + ring for w in injectors(s)]
    return np.vstack(pts), np.repeat(np.arange(len(pts)), n)


def capture_fractions(starts, ends, center, radius):
    """Earliest fraction of each step segment at which it enters the disk, or infinity."""
    delta, offset = ends - starts, starts - center
    a = np.sum(delta * delta, axis=1)
    b = 2 * np.sum(offset * delta, axis=1)
    c = np.sum(offset * offset, axis=1) - radius * radius
    disc = b * b - 4 * a * c
    fraction = np.full(len(starts), np.inf)
    fraction[c <= 0] = 0
    ok = (a > 0) & (b < 0) & (c > 0) & (disc >= 0)
    root = 2 * c[ok] / (-b[ok] + np.sqrt(disc[ok]))
    fraction[ok] = np.where((root >= 0) & (root <= 1), root, np.inf)
    return fraction


def order_cyclic(points):
    rel = points - points.mean(axis=0)
    return points[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]


def front_of(points, source, n_inj):
    """One closed outline per injector, each ordered about its own centroid."""
    return [order_cyclic(points[source == k]) for k in range(n_inj)]


def capture_target(s, n):
    value = n * s['target_percent'] / 100
    nearest = round(value)
    return max(1, int(nearest if math.isclose(value, nearest, abs_tol=1e-10) else math.ceil(value)))


def simulate(s):
    """Track the particles. Returns a dict of results; never prompts."""
    pos, weight, coef, _ = source_field(s)
    prods = np.array([[w['x'], w['y']] for w in producers(s)])
    particles, source = initial_particles(s)
    n, n_inj = len(particles), len(injectors(s))
    target = capture_target(s, n)
    active, captured = np.ones(n, dtype=bool), np.full(n, np.nan)
    captured_by = np.full(n, -1)
    times, history = [0.0], [particles.copy()]
    fronts, front_times = [front_of(particles, source, n_inj)], [0.0]
    breakthrough, t, steps = None, 0.0, 0
    horizon = s['duration_days'] if s['stop_mode'] == 'time' else s['capture_time_limit_days']
    status = 'duration_reached' if s['stop_mode'] == 'time' else 'capture_limit_reached'
    walls = active_walls(s)
    for step in range(1, math.ceil(horizon / s['dt_days']) + 1):
        out_t = min(step * s['dt_days'], horizon)
        while t < out_t:
            if not active.any():
                t = horizon
                break
            ids = np.flatnonzero(active)
            starts = particles[ids].copy()
            delta = starts[:, None, :] - pos[None, :, :]
            d2 = np.sum(delta ** 2, axis=2)
            if np.any(d2 <= 0):
                raise RuntimeError('A particle reached an ideal point well; reduce dt_days.')
            v = coef * np.sum(delta * (weight[None, :] / d2)[:, :, None], axis=1)
            speed = np.linalg.norm(v, axis=1)
            moving = speed > 0
            near = s['max_step_fraction'] * np.sqrt(d2.min(axis=1)[moving]) / speed[moving]
            h = min(out_t - t, float(near.min()) if moving.any() else s['dt_days'])
            for axis, wall in walls:
                inward = v[:, axis] < 0
                if inward.any():
                    h = min(h, float(np.min(-.5 * (starts[inward, axis] - wall) / v[inward, axis])))
            if h <= 0 or t + h == t:
                raise RuntimeError('Time step is too small; check the geometry, rates and numerical settings.')
            ends = starts + h * v
            per_prod = np.array([capture_fractions(starts, ends, c, s['capture_radius_ft']) for c in prods])
            which = np.argmin(per_prod, axis=0)
            fr = per_prod[which, np.arange(len(ids))]
            hits, stop_fr = np.isfinite(fr), 1.0
            if s['stop_mode'] == 'capture':
                remaining = target - int((~active).sum())
                if hits.sum() >= remaining:
                    stop_fr = float(np.sort(fr[hits])[remaining - 1])
            hits &= fr <= stop_fr
            if breakthrough is None and hits.any():
                first = float(fr[hits].min())
                breakthrough = t + h * first
                snap = particles.copy()
                snap[ids] = starts + h * first * v
                fronts.append(front_of(snap, source, n_inj))
                front_times.append(breakthrough)
            particles[ids] = starts + h * stop_fr * v
            if hits.any():
                particles[ids[hits]] = starts[hits] + (h * fr[hits])[:, None] * v[hits]
                captured[ids[hits]] = t + h * fr[hits]
                captured_by[ids[hits]] = which[hits]
                active[ids[hits]] = False
            for axis, wall in walls:
                if np.any(particles[:, axis] < wall):
                    raise RuntimeError('A particle crossed a no-flow wall; reduce dt_days.')
            t += h * stop_fr
            steps += 1
            if s['stop_mode'] == 'capture' and (~active).sum() >= target:
                status = 'capture_target_reached'
                break
        times.append(t)
        history.append(particles.copy())
        if status == 'capture_target_reached' or t >= horizon:
            break
    if breakthrough is None:
        fronts.append(front_of(particles, source, n_inj))
        front_times.append(t)
    times, history = np.asarray(times), np.asarray(history)
    end = breakthrough if breakthrough is not None else t
    # front_every_n_steps for ordinary runs (5 days in the book case), more often for
    # short runs, less often for long ones so that about 20 to 40 outlines are drawn
    stride = min(s['front_every_n_steps'], max(1, int(end / s['dt_days'] / 20)))
    stride = max(stride, int(end / s['dt_days'] / 40))
    keep = np.flatnonzero(times < end)[::stride]
    fronts = [front_of(history[i], source, n_inj) for i in keep] + [fronts[-1]]
    front_times = [float(times[i]) for i in keep] + [end]
    return dict(settings=s, times=times, history=history, source=source, captured_time=captured,
                captured_by=captured_by, active=active, fronts=fronts, front_times=np.asarray(front_times),
                breakthrough_time=breakthrough, front_stride=stride, capture_target=target,
                breakthrough_percent=None if breakthrough is None else float(np.sum(captured <= breakthrough) / n * 100),
                status=status, complete=status != 'capture_limit_reached', steps=steps, n=n)


# ------------------------------------------------------------------ plots
def _limits(points, s=None, top_space=False):
    points = np.asarray(points).reshape(-1, 2)
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = np.maximum(hi - lo, 1) * .10
    lo, hi = lo - pad, hi + pad
    if s is not None:
        for axis, wall in active_walls(s):
            lo[axis] = wall
    if top_space:
        hi[1] += .14 * (hi[1] - lo[1])
    return [(float(lo[i]), float(hi[i])) for i in range(2)]


def _style(ax, limits):
    ax.set(xlim=limits[0], ylim=limits[1], xlabel='x (ft)', ylabel='y (ft)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.15)


def _walls(ax, s):
    for axis, wall in active_walls(s):
        (ax.axvline if axis == 0 else ax.axhline)(wall, color='0.35', lw=1)


def _wells(ax, s, labels=False, ghosts=False):
    for group, color, marker, kind, prod in ((injectors(s), 'tab:green', '^', 'Injector', False),
                                            (producers(s), 'tab:red', 'o', 'Producer', True)):
        xy = np.array([[w['x'], w['y']] for w in group])
        ax.scatter(xy[:, 0], xy[:, 1], color=color, marker=marker, s=55, zorder=5, label=kind + 's' if len(group) > 1 else kind)
        if labels:
            for w in group:
                ax.annotate(f"{w['name']} ({w['x']:g}, {w['y']:g}) ft, {w['rate']:g} B/D", (w['x'], w['y']),
                            xytext=(8, 9 if not prod else -18), textcoords='offset points', fontsize=8,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.75))
        if ghosts and active_walls(s):
            img = np.array([p for w in group for p in reflected(w['x'], w['y'], s, prod)[1:]])
            ax.scatter(img[:, 0], img[:, 1], marker=marker, edgecolors=color, facecolors='none',
                       alpha=.30, s=50, label=f'Image {kind.lower()}s')


def boundary_text(s):
    parts = [f"{'x' if a == 0 else 'y'} >= {w:g} ft" for a, w in active_walls(s)]
    return 'No boundaries (unbounded)' if not parts else 'No-flow walls; physical domain: ' + ', '.join(parts)


def _geometry(ax, s):
    pts = np.array([[w['x'], w['y']] for w in s['wells']])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = max(float(np.max(hi - lo)), 10)
    limits = [(lo[i] - .32 * span, hi[i] + .40 * span) for i in range(2)]
    if active_walls(s):
        lower = np.array([v[0] for v in limits])
        for axis, wall in active_walls(s):
            lower[axis] = wall
        ax.add_patch(Rectangle(lower, limits[0][1] - lower[0], limits[1][1] - lower[1], color='aliceblue', zorder=-2))
    _walls(ax, s)
    _wells(ax, s, labels=True, ghosts=True)
    notes = []
    for i in injectors(s):
        for p in producers(s):
            ax.plot([i['x'], p['x']], [i['y'], p['y']], '--', color='0.55', lw=.8)
            notes.append(f"{i['name']}-{p['name']} distance: {math.hypot(i['x'] - p['x'], i['y'] - p['y']):.2f} ft")
    ax.text(.02, .02, '\n'.join(notes[:6]), transform=ax.transAxes, va='bottom', fontsize=8,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    _style(ax, limits)
    ax.set_title('Well geometry and image wells' if active_walls(s) else 'Well geometry - unbounded')
    ax.legend(fontsize=7, loc='upper left', ncol=2)


def _curve(sim, until=None):
    end = float(sim['times'][-1]) if until is None else until
    arr = np.sort(sim['captured_time'][sim['captured_time'] <= end])
    return np.r_[0, arr, end], np.r_[0, np.arange(1, len(arr) + 1) * 100 / sim['n'], len(arr) * 100 / sim['n']]


def _draw_fronts(ax, fronts, front_times, style='-', color=None, label=None):
    colors = plt.cm.viridis(np.linspace(.15, .95, len(front_times)))
    for k, (outline, c) in enumerate(zip(fronts, colors)):
        for poly in outline:
            p = np.vstack([poly, poly[0]])
            ax.plot(p[:, 0], p[:, 1], style, color=color or c, lw=.75 if color is None else 1.7,
                    label=label if (label and k == 0) else None)
            label = None if color is not None else label


def plot_results(sim):
    s, n = sim['settings'], sim['n']
    fig, axs = plt.subplots(2, 2, figsize=(13, 11), layout='constrained')
    _geometry(axs[0, 0], s)
    ax = axs[0, 1]
    for i in range(n):
        p = sim['history'][:, i]
        ax.plot(p[:, 0], p[:, 1], lw=.8)
    _wells(ax, s)
    _walls(ax, s)
    wells_xy = np.array([[w['x'], w['y']] for w in s['wells']])
    _style(ax, _limits(np.vstack([sim['history'].reshape(-1, 2), wells_xy]), s))
    ax.set_title(f"Paths: {(~sim['active']).sum()}/{n} captured at {sim['times'][-1]:.2f} days")
    ax = axs[1, 0]
    _draw_fronts(ax, sim['fronts'], sim['front_times'])
    _wells(ax, s)
    _walls(ax, s)
    allfront = np.concatenate([p for outline in sim['fronts'] for p in outline])
    _style(ax, _limits(np.vstack([allfront, wells_xy]), s, top_space=True))
    bt = sim['breakthrough_time']
    ax.set_title(f'Fronts through breakthrough ({bt:.2f} days)' if bt is not None else 'Fronts - breakthrough not reached')
    ax.text(.02, .98, f"{s['particles_per_injector']} particles per injector\n"
            f"Every {s['dt_days'] * sim['front_stride']:g} days + final front", transform=ax.transAxes,
            fontsize=8, va='top', bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    ax = axs[1, 1]
    ax.step(*_curve(sim), where='post', color='tab:orange', lw=1.7)
    if bt is not None:
        ax.axvline(bt, color='0.5', ls='--', lw=1)
        ax.scatter(bt, sim['breakthrough_percent'], color='black', s=22, zorder=5)
        ax.annotate(f"Breakthrough: {bt:.2f} days\n{sim['breakthrough_percent']:.2f}% captured",
                    (bt, sim['breakthrough_percent']), xytext=(20, 25), textcoords='offset points',
                    fontsize=8, arrowprops=dict(arrowstyle='->', color='0.4'))
    else:
        ax.text(.03, .95, 'No particle arrived during this run.', transform=ax.transAxes, va='top', fontsize=9)
    if s['stop_mode'] == 'capture':
        ax.axhline(sim['capture_target'] / n * 100, color='0.6', ls=':', lw=1)
    ax.set(xlim=(0, sim['times'][-1] * 1.04), ylim=(0, 100), xlabel='Time (days)',
           ylabel='Particle recovery (%)', title=f'Captured particles / {n} x 100')
    ax.grid(alpha=.15)
    fig.suptitle(s['name'] + ('' if sim['complete'] else ' - target not reached'), fontsize=15)
    return fig


def _positions_at(sim, time):
    j = np.searchsorted(sim['times'], time)
    if j == 0:
        return sim['history'][0]
    if j >= len(sim['times']):
        return sim['history'][-1]
    a, b = sim['times'][j - 1:j + 1]
    f = (time - a) / (b - a)
    return sim['history'][j - 1] * (1 - f) + sim['history'][j] * f


def boundary_comparison(sim):
    """Fronts with and without the walls at the same time (no later than either breakthrough)."""
    s = sim['settings']
    if not active_walls(s):
        return None, None
    time = sim['breakthrough_time'] if sim['breakthrough_time'] is not None else float(sim['times'][-1])
    free = simulate({**s, 'boundary': 'none', 'stop_mode': 'time', 'duration_days': time})
    if free['breakthrough_time'] is not None:
        time = min(time, free['breakthrough_time'])
    n_inj = len(injectors(s))
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    pts = []
    for run, label, color, style in ((sim, 'Selected no-flow walls', 'tab:blue', '-'),
                                    (free, 'Unbounded (no images)', 'tab:orange', '--')):
        at = sim['fronts'][-1] if (run is sim and time == sim['breakthrough_time']) else \
            front_of(_positions_at(run, time), run['source'], n_inj)
        pts += at
        _draw_fronts(ax, [at], [time], style=style, color=color, label=label)
    _wells(ax, s)
    _walls(ax, s)
    _style(ax, _limits(np.concatenate(pts)))
    ax.set_title(f'Fronts at the same elapsed time: {time:.2f} days')
    ax.legend(fontsize=9)
    return fig, time


def animate(sim):
    s, n = sim['settings'], sim['n']
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    paths = [axs[0].plot([], [], lw=.8)[0] for _ in range(n)]
    dots = axs[0].scatter([], [], s=12, color='black')
    for ax in axs[:2]:
        _wells(ax, s)
        _walls(ax, s)
    wells_xy = np.array([[w['x'], w['y']] for w in s['wells']])
    _style(axs[0], _limits(np.vstack([sim['history'].reshape(-1, 2), wells_xy]), s))
    allfront = np.concatenate([p for outline in sim['fronts'] for p in outline])
    _style(axs[1], _limits(np.vstack([allfront, wells_xy]), s))
    lines = []
    for outline, color in zip(sim['fronts'], plt.cm.viridis(np.linspace(.15, .95, len(sim['front_times'])))):
        lines.append([axs[1].plot(*np.vstack([p, p[0]]).T, color=color, lw=.8, visible=False)[0] for p in outline])
    curve = axs[2].step([], [], where='post', color='tab:orange')[0]
    axs[2].set(xlim=(0, sim['times'][-1] * 1.04), ylim=(0, 100), xlabel='Time (days)', ylabel='Particle recovery (%)')
    bt = sim['breakthrough_time']

    def update(k):
        time = sim['times'][k]
        for i, line in enumerate(paths):
            p = sim['history'][:k + 1, i]
            line.set_data(p[:, 0], p[:, 1])
        alive = np.isnan(sim['captured_time']) | (sim['captured_time'] > time)
        dots.set_offsets(sim['history'][k, alive])
        for group, ft in zip(lines, sim['front_times']):
            for line in group:
                line.set_visible(ft <= time)
        curve.set_data(*_curve(sim, time))
        axs[0].set_title(f'Particle paths - {time:.2f} days')
        axs[1].set_title('Fronts frozen at breakthrough' if bt is not None and time >= bt else 'Front outlines')
        axs[2].set_title(f'{n - int(alive.sum())}/{n} captured')
        return paths + [dots, curve]
    frames = sorted(set(range(0, len(sim['times']), s['animation_stride'])) | {len(sim['times']) - 1})
    return FuncAnimation(fig, update, frames=frames, interval=s['animation_interval_ms'], repeat=False, blit=False)


# ------------------------------------------------------------------ output
def summary(s):
    lines = [s['name']]
    for w in s['wells']:
        kind = 'injector' if w['type'] == 'I' else 'producer'
        lines.append(f"  {w['name']:6s} {kind:8s} at ({w['x']:g}, {w['y']:g}) ft, {w['rate']:g} bbl/day")
    lines += [f"Thickness {s['thickness_ft']:g} ft; porosity {s['porosity']:g}",
              f"{s['particles_per_injector']} particles per injector; starting radius {s['initial_radius_ft']:g} ft; "
              f"capture radius {s['capture_radius_ft']:g} ft", boundary_text(s)]
    if s['stop_mode'] == 'capture':
        lines.append(f"Stop when at least {s['target_percent']:.6g}% of the particles are captured "
                     f"(safety limit {s['capture_time_limit_days']:g} days).")
    else:
        lines.append(f"Run for {s['duration_days']:g} days.")
    return '\n'.join(lines)


def report(sim, comparison_time=None):
    s, n = sim['settings'], sim['n']
    count = int((~sim['active']).sum())
    bt = sim['breakthrough_time']
    lines = [summary(s), '', f"Status: {sim['status']}",
             f"Finished at {sim['times'][-1]:.4f} days; captured {count}/{n} ({count / n * 100:.4f}%).",
             'Breakthrough: not reached during this run.' if bt is None else
             f"Breakthrough: {bt:.4f} days; {sim['breakthrough_percent']:.4f}% captured."]
    for k, p in enumerate(producers(s)):
        lines.append(f"  captured by {p['name']}: {int(np.sum(sim['captured_by'] == k))}")
    if not sim['complete']:
        lines.append('The capture target was NOT reached. These are partial results.')
    if comparison_time is not None:
        lines += ['', f'Boundary comparison: both fronts shown at {comparison_time:.4f} days.',
                  'Only the image wells are removed for the comparison; the unbounded case may cross the walls.']
    lines += ['', 'Recovery is the percentage of particles captured, not oil recovery.',
              'Forward Euler with local substeps and segment/circle capture; times are numerical estimates.']
    return '\n'.join(lines) + '\n'


def save_run(sim, input_path, comparison_time=None):
    s = sim['settings']
    root = Path(s['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    folder, k = root / stamp, 0
    while folder.exists():
        k += 1
        folder = root / f'{stamp}_{k}'
    folder.mkdir()
    shutil.copy(input_path, folder / Path(input_path).name)
    shutil.copy(Path(input_path).parent / s['wells_file'], folder / Path(s['wells_file']).name)
    text = report(sim, comparison_time)
    (folder / 'results.txt').write_text(text, encoding='utf-8')
    names_i = [w['name'] for w in injectors(s)]
    names_p = [w['name'] for w in producers(s)]
    rows = ['particle  from    captured_by  time_days']
    for i in range(sim['n']):
        t = sim['captured_time'][i]
        by = names_p[sim['captured_by'][i]] if sim['captured_by'][i] >= 0 else '-'
        rows.append(f"{i + 1:<9d} {names_i[sim['source'][i]]:<7s} {by:<12s} {t:.4f}" if np.isfinite(t)
                    else f"{i + 1:<9d} {names_i[sim['source'][i]]:<7s} {by:<12s} -")
    (folder / 'capture_times.txt').write_text('# Arrival time of each particle at a producer\n' + '\n'.join(rows) + '\n',
                                              encoding='utf-8')
    return folder, text


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('stream_input.txt')
    try:
        s = read_case(path)
    except InputError as e:
        sys.exit(f"Input error: {e}")
    print('Case:\n' + summary(s) + '\n\nRunning the simulation...')
    try:
        sim = simulate(s)
    except RuntimeError as e:
        sys.exit(f"Unable to run: {e}")
    fig = plot_results(sim)
    comparison, ctime = boundary_comparison(sim)
    folder, text = save_run(sim, path, ctime)
    fig.savefig(folder / 'results.png', dpi=170)
    if comparison is not None:
        comparison.savefig(folder / 'boundary_comparison.png', dpi=170)
    if yes(s['animate']):
        print('Saving the animation (this takes a while)...')
        animate(sim).save(folder / 'stream_animation.gif', writer=PillowWriter(fps=max(1, 1000 // s['animation_interval_ms'])))
    print('\n' + text + f'Saved results to: {folder}')
    if yes(s['show_plots']):
        matplotlib.use('TkAgg', force=True)
        plt.show()
    return 0 if sim['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
