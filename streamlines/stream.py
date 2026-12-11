"""Single-file streamline teaching tool, based on book Example 13.0 (pp. 209-211).

Install dependencies: python -m pip install numpy matplotlib
Run normally for the console menu. Enter accepts a displayed default; q cancels.
  python stream_generalized.py
  python stream_generalized.py --book --no-show
  python stream_generalized.py --settings path/to/settings.json --no-show

One injector and one producer have equal, opposite CONSTANT rates. The rock is
uniform and isotropic, with 2-D, single-phase incompressible flow (book Eq. 13.144).
No pressure solution, saturation calculation, or multiphase oil recovery is implied.
Boundaries can be absent, vertical, horizontal, or two perpendicular axis-aligned
walls. The physical side is RIGHT of a vertical wall and ABOVE a horizontal wall.
Same-sign image wells enforce no flow. Other boundary shapes are not supported.

The core calculation never prompts. Scripts/notebooks can call
simulate(make_settings(injector_x_ft=..., producer_x_ft=..., ...)).
Forward Euler, local near-well substeps, and segment/circle capture are retained
from the checked corrected version. dt_days is both the recording interval and
an upper limit on Euler steps. Numerical estimates require convergence checks
when geometry/rates change. Fronts are centroid-angle polygons, not convex hulls.
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


# ---- BOOK PRESET: retain these to reproduce Example 13.0. --------------------
BOOK_EXAMPLE = {
    'name': 'Example 13.0 - Sweep Example',
    'injector_x_ft': 467.0, 'injector_y_ft': 125.0,
    'producer_x_ft': 125.0, 'producer_y_ft': 467.0,
    'rate_bbl_day': 1000.0, 'thickness_ft': 25.0, 'porosity': 0.20,
    'particle_count': 36, 'initial_radius_ft': 1.0, 'capture_radius_ft': 2.0,
    'boundary': 'corner', 'boundary_x_ft': 0.0, 'boundary_y_ft': 0.0,
    'stop_mode': 'capture', 'target_percent': 100.0 * 30 / 36,
    'duration_days': 1000.0, 'animate': False,
}

# ---- EDITABLE CUSTOM DEFAULTS: console Enter uses these values. --------------
# Change any physical input here; it will not alter the book preset.
CUSTOM_DEFAULTS = {**BOOK_EXAMPLE, 'name': 'Custom sweep case'}
# Examples:
# CUSTOM_DEFAULTS['producer_x_ft'] = 200.0
# CUSTOM_DEFAULTS['particle_count'] = 72

# ---- ADVANCED SETTINGS: normally leave these unchanged. ---------------------
ADVANCED_SETTINGS = {
    'dt_days': 0.05, 'max_step_fraction': 0.0005,
    'front_every_n_steps': 100,
    'capture_time_limit_days': 5000.0,
    'animation_stride': 100, 'animation_interval_ms': 70,
}


def make_settings(custom=False, **changes):
    """Build independent settings without prompting or changing global defaults."""
    settings = {**(CUSTOM_DEFAULTS if custom else BOOK_EXAMPLE), **ADVANCED_SETTINGS}
    unknown = set(changes) - set(settings)
    if unknown:
        raise ValueError('Unknown settings: ' + ', '.join(sorted(unknown)))
    settings.update(changes)
    validate_settings(settings)
    return settings


def active_walls(settings):
    walls = []
    if settings['boundary'] in ('vertical', 'corner'):
        walls.append((0, settings['boundary_x_ft']))
    if settings['boundary'] in ('horizontal', 'corner'):
        walls.append((1, settings['boundary_y_ft']))
    return walls


def well_positions(settings):
    return (np.array([settings['injector_x_ft'], settings['injector_y_ft']]),
            np.array([settings['producer_x_ft'], settings['producer_y_ft']]))


def capture_target(settings):
    value = settings['particle_count'] * settings['target_percent'] / 100
    nearest = round(value)
    return max(1, int(nearest if math.isclose(value, nearest, rel_tol=0, abs_tol=1e-10)
                      else math.ceil(value)))


def validate_settings(s):
    for name in ('injector_x_ft', 'injector_y_ft', 'producer_x_ft', 'producer_y_ft',
                 'boundary_x_ft', 'boundary_y_ft', 'rate_bbl_day', 'thickness_ft',
                 'porosity', 'initial_radius_ft', 'capture_radius_ft', 'target_percent',
                 'duration_days', 'dt_days', 'max_step_fraction', 'capture_time_limit_days'):
        value = s[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number.')
    for name in ('rate_bbl_day', 'thickness_ft', 'porosity', 'initial_radius_ft',
                 'capture_radius_ft', 'target_percent', 'duration_days', 'dt_days',
                 'max_step_fraction', 'capture_time_limit_days'):
        if s[name] <= 0:
            raise ValueError(f'{name} must be greater than zero.')
    if s['porosity'] > 1:
        raise ValueError('Porosity must be a fraction between 0 and 1; enter 0.20 for 20%.')
    if s['target_percent'] > 100:
        raise ValueError('The target percentage cannot exceed 100%.')
    if s['max_step_fraction'] > .1:
        raise ValueError('max_step_fraction must be at most 0.1.')
    for name in ('particle_count', 'front_every_n_steps', 'animation_stride', 'animation_interval_ms'):
        if isinstance(s[name], bool) or not isinstance(s[name], int) or s[name] < 1:
            raise ValueError(f'{name} must be a positive integer.')
    if s['particle_count'] < 3:
        raise ValueError('Use at least 3 particles to form a front outline.')
    if s['boundary'] not in ('none', 'vertical', 'horizontal', 'corner'):
        raise ValueError('Boundary must be none, vertical, horizontal, or corner.')
    if s['stop_mode'] not in ('capture', 'time'):
        raise ValueError('Stop mode must be capture or time.')
    if not isinstance(s['animate'], bool):
        raise ValueError('animate must be true or false.')
    if not isinstance(s['name'], str) or not s['name'].strip():
        raise ValueError('The case must have a name.')
    inj, prod = well_positions(s)
    if np.linalg.norm(inj - prod) <= s['initial_radius_ft'] + s['capture_radius_ft']:
        raise ValueError('Move the wells farther apart: the starting and capture circles must not overlap.')
    for axis, wall in active_walls(s):
        side = 'right of' if axis == 0 else 'above'
        label = 'x' if axis == 0 else 'y'
        if inj[axis] - wall <= s['initial_radius_ft']:
            raise ValueError(f'The entire starting circle must be {side} the wall at {label} = {wall:g} ft.')
        if prod[axis] - wall <= s['capture_radius_ft']:
            raise ValueError(f'The entire producer capture circle must be {side} the wall at {label} = {wall:g} ft.')


def build_wells(settings):
    inj, prod = well_positions(settings)
    def reflected(point, producer=False):
        x, y = point
        a, b = settings['boundary_x_ft'], settings['boundary_y_ft']
        real, horizontal, vertical, both = (x, y), (x, 2*b-y), (2*a-x, y), (2*a-x, 2*b-y)
        if settings['boundary'] == 'corner':
            # Preserve the book-case summation order for reproducibility.
            return [real, vertical, horizontal, both] if producer else [real, horizontal, vertical, both]
        if settings['boundary'] == 'vertical':
            return [real, vertical]
        if settings['boundary'] == 'horizontal':
            return [real, horizontal]
        return [real]
    return reflected(inj), reflected(prod, producer=True)


def make_initial_particles(settings):
    n = settings['particle_count']
    angles = list(np.arange(n) * (360.0 / n))
    if n % 4 == 0:
        angles = [angles[n // 4]] + [a for i, a in enumerate(angles) if i != n // 4]
    else:
        angles = np.arange(n) * (360.0 / n) + 90
    radians = np.radians(angles)
    inj, _ = well_positions(settings)
    return inj + settings['initial_radius_ft'] * np.c_[np.cos(radians), np.sin(radians)]


def order_points_cyclic(points):
    relative = points - points.mean(axis=0)
    return points[np.argsort(np.arctan2(relative[:, 1], relative[:, 0]))]


def total_velocity(points, settings):
    """Book Eq. 13.144, vectorized; points has shape (particle_count, 2)."""
    injectors, producers = build_wells(settings)
    delta = np.asarray(points)[:, None, :] - np.asarray(injectors + producers)[None, :, :]
    distance2 = np.sum(delta * delta, axis=2)
    if np.any(distance2 <= 0):
        raise ValueError('Velocity at an ideal point well is undefined.')
    signs = np.r_[np.ones(len(injectors)), -np.ones(len(producers))]
    coefficient = settings['rate_bbl_day'] * 5.615 / (2 * np.pi * settings['thickness_ft'] * settings['porosity'])
    return coefficient * np.sum(delta * (signs[None, :] / distance2)[:, :, None], axis=1)


def capture_fractions(starts, ends, center, radius):
    """Earliest disk intersection along each Euler segment, or infinity."""
    delta, offset = ends - starts, starts - center
    a = np.sum(delta * delta, axis=1)
    b = 2 * np.sum(offset * delta, axis=1)
    c = np.sum(offset * offset, axis=1) - radius * radius
    discriminant = b*b - 4*a*c
    fraction = np.full(len(starts), np.inf)
    fraction[c <= 0] = 0
    valid = (a > 0) & (b < 0) & (c > 0) & (discriminant >= 0)
    root = 2*c[valid] / (-b[valid] + np.sqrt(discriminant[valid]))
    fraction[valid] = np.where((root >= 0) & (root <= 1), root, np.inf)
    return fraction


def simulate(settings=None):
    """Run without console input. Return arrays and explicit completion status.

    Time runs may finish before breakthrough. Capture runs that reach the safety
    horizon are returned as incomplete, with their partial results preserved.
    """
    s = make_settings(**(settings or {}))
    injectors, producers = build_wells(s)
    wells = np.asarray(injectors + producers)
    signs = np.r_[np.ones(len(injectors)), -np.ones(len(producers))]
    coefficient = s['rate_bbl_day'] * 5.615 / (2*np.pi*s['thickness_ft']*s['porosity'])
    producer = np.asarray(producers[0])
    particles = make_initial_particles(s)
    n, target = s['particle_count'], capture_target(s)
    active, captured = np.ones(n, dtype=bool), np.full(n, np.nan)
    times, history = [0.0], [particles.copy()]
    front_times, fronts = [0.0], [order_points_cyclic(particles)]
    breakthrough = None
    t, internal_steps = 0.0, 0
    horizon = s['duration_days'] if s['stop_mode'] == 'time' else s['capture_time_limit_days']
    status = 'duration_reached' if s['stop_mode'] == 'time' else 'capture_limit_reached'
    for step in range(1, math.ceil(horizon / s['dt_days']) + 1):
        output_time = min(step * s['dt_days'], horizon)
        while t < output_time:
            if not active.any():
                t = horizon  # A timed run can continue with every particle captured.
                break
            ids = np.flatnonzero(active)
            starts = particles[ids].copy()
            delta = starts[:, None, :] - wells[None, :, :]
            distance2 = np.sum(delta ** 2, axis=2)
            if np.any(distance2 <= 0):
                raise RuntimeError('A particle reached an ideal point well; reduce the time step.')
            velocity = coefficient * np.sum(delta * (signs[None, :] / distance2)[:, :, None], axis=1)
            speed = np.linalg.norm(velocity, axis=1)
            moving = speed > 0
            nearby_dt = s['max_step_fraction'] * np.sqrt(distance2.min(axis=1)[moving]) / speed[moving]
            h = min(output_time-t, float(nearby_dt.min()) if moving.any() else s['dt_days'])
            for axis, wall in active_walls(s):
                inward = velocity[:, axis] < 0
                if inward.any():
                    h = min(h, float(np.min(-.5*(starts[inward, axis]-wall)/velocity[inward, axis])))
            if h <= 0 or t+h == t:
                raise RuntimeError('Time step is too small; check geometry, rate, and numerical settings.')
            fractions = capture_fractions(starts, starts+h*velocity, producer, s['capture_radius_ft'])
            hits, stop_fraction = np.isfinite(fractions), 1.0
            if s['stop_mode'] == 'capture':
                remaining = target - int((~active).sum())
                if hits.sum() >= remaining:
                    stop_fraction = float(np.sort(fractions[hits])[remaining-1])
            hits &= fractions <= stop_fraction
            if breakthrough is None and hits.any():
                first = float(fractions[hits].min())
                breakthrough = t+h*first
                fronts.append(order_points_cyclic(starts+h*first*velocity))
                front_times.append(breakthrough)
            particles[ids] = starts+h*stop_fraction*velocity
            if hits.any():
                particles[ids[hits]] = starts[hits] + (h*fractions[hits])[:, None]*velocity[hits]
                captured[ids[hits]] = t+h*fractions[hits]
                active[ids[hits]] = False
            for axis, wall in active_walls(s):
                if np.any(particles[:, axis] < wall):
                    raise RuntimeError('A particle crossed a no-flow wall; reduce the time step.')
            t += h*stop_fraction
            internal_steps += 1
            if s['stop_mode'] == 'capture' and (~active).sum() >= target:
                status = 'capture_target_reached'
                break
        times.append(t)
        history.append(particles.copy())
        if breakthrough is None and step % s['front_every_n_steps'] == 0:
            fronts.append(order_points_cyclic(particles))
            front_times.append(t)
        if status == 'capture_target_reached' or t >= horizon:
            break
    if breakthrough is None and front_times[-1] != t:
        fronts.append(order_points_cyclic(particles))
        front_times.append(t)
    # Keep the book's 5-day spacing, but use more of the existing output frames
    # for short custom runs where that spacing would hide almost all front growth.
    times, history = np.asarray(times), np.asarray(history)
    front_end = breakthrough if breakthrough is not None else t
    front_stride = min(s['front_every_n_steps'], max(1, int(front_end / s['dt_days'] / 20)))
    available = np.flatnonzero(times < front_end)[::front_stride]
    final_front = fronts[-1]  # Exact breakthrough segment, or final timed-run front.
    fronts = [order_points_cyclic(history[i]) for i in available] + [final_front]
    front_times = [float(times[i]) for i in available] + [front_end]
    return dict(settings=s, injectors=injectors, producers=producers, times=np.asarray(times),
                position_history=np.asarray(history), captured_time=captured, active=active,
                final_particles=particles.copy(), front_times=np.asarray(front_times),
                front_polylines=fronts, breakthrough_time=breakthrough,
                effective_front_stride=front_stride,
                breakthrough_percent=None if breakthrough is None else float(np.sum(captured <= breakthrough)/n*100),
                capture_target=target, status=status, complete=status != 'capture_limit_reached',
                internal_steps=internal_steps)


def _map_limits(points, settings=None, top_space=False):
    points = np.asarray(points).reshape(-1, 2)
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = np.maximum(hi-lo, 1)*.10
    lo, hi = lo-pad, hi+pad
    if settings is not None:
        for axis, wall in active_walls(settings):
            lo[axis] = wall
    if top_space:
        hi[1] += .14*(hi[1]-lo[1])
    return [(float(lo[i]), float(hi[i])) for i in range(2)]


def _style_map(ax, limits):
    ax.set(xlim=limits[0], ylim=limits[1], xlabel='x (ft)', ylabel='y (ft)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.15)


def _draw_walls(ax, settings):
    for axis, wall in active_walls(settings):
        (ax.axvline if axis == 0 else ax.axhline)(wall, color='0.35', lw=1)


def _draw_wells(ax, sim, ghosts=False, labels=False):
    for wells, color, marker, name in ((sim['injectors'], 'tab:green', '^', 'Injector'),
                                      (sim['producers'], 'tab:red', 'o', 'Producer')):
        p = wells[0]
        ax.scatter(*p, color=color, marker=marker, s=55, zorder=5, label=name)
        if labels:
            ax.annotate(f'{name} ({p[0]:g}, {p[1]:g}) ft', p, xytext=(8, 9 if name == 'Injector' else -18),
                        textcoords='offset points', fontsize=8,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.75))
        if ghosts and len(wells) > 1:
            other = np.asarray(wells[1:])
            ax.scatter(other[:, 0], other[:, 1], marker=marker, edgecolors=color,
                       facecolors='none', alpha=.30, s=50, label=f'Image {name.lower()}s')


def boundary_description(s):
    parts = [f"{'x' if axis == 0 else 'y'} >= {wall:g} ft" for axis, wall in active_walls(s)]
    return 'No boundaries (unbounded)' if not parts else 'No-flow walls; physical domain: ' + ', '.join(parts)


def _draw_geometry(ax, sim):
    s = sim['settings']
    points = np.asarray(sim['injectors']+sim['producers'])
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = max(float(np.max(hi-lo)), 10)
    limits = [(lo[i]-.32*span, hi[i]+.40*span) for i in range(2)]
    if active_walls(s):
        lower = np.array([v[0] for v in limits])
        for axis, wall in active_walls(s):
            lower[axis] = wall
        ax.add_patch(Rectangle(lower, limits[0][1]-lower[0], limits[1][1]-lower[1],
                               color='aliceblue', zorder=-2))
    _draw_walls(ax, s)
    _draw_wells(ax, sim, ghosts=True, labels=True)
    inj, prod = well_positions(s)
    ax.plot([inj[0], prod[0]], [inj[1], prod[1]], '--', color='0.55', lw=.8)
    notes = [f'Interwell distance: {np.linalg.norm(inj-prod):.2f} ft']
    for axis, wall in active_walls(s):
        axis_name = 'x' if axis == 0 else 'y'
        notes.append(f'{axis_name} = {wall:g} wall distances: injector {inj[axis]-wall:g} ft; producer {prod[axis]-wall:g} ft')
        for p in (inj, prod):
            foot = p.copy()
            foot[axis] = wall
            ax.plot([p[0], foot[0]], [p[1], foot[1]], ':', color='0.6', lw=.7)
    ax.text(.02, .02, '\n'.join(notes), transform=ax.transAxes, va='bottom', fontsize=8,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    _style_map(ax, limits)
    ax.set_title('Well geometry and image wells' if active_walls(s) else 'Well geometry - unbounded')
    ax.legend(fontsize=7, loc='upper left', ncol=2)


def _curve(sim, until=None):
    end = float(sim['times'][-1]) if until is None else until
    arrivals = np.sort(sim['captured_time'][sim['captured_time'] <= end])
    n = sim['settings']['particle_count']
    return np.r_[0, arrivals, end], np.r_[0, np.arange(1, len(arrivals)+1)*100/n, len(arrivals)*100/n]


def plot_results(sim):
    s, n = sim['settings'], sim['settings']['particle_count']
    fig, axs = plt.subplots(2, 2, figsize=(13, 11), layout='constrained')
    _draw_geometry(axs[0, 0], sim)
    ax = axs[0, 1]
    for i in range(n):
        p = sim['position_history'][:, i]
        ax.plot(p[:, 0], p[:, 1], lw=.8)
    _draw_wells(ax, sim)
    _draw_walls(ax, s)
    path_extent = np.vstack([sim['position_history'].reshape(-1, 2), well_positions(s)])
    _style_map(ax, _map_limits(path_extent, s))
    ax.set_title(f"Paths: {(~sim['active']).sum()}/{n} captured at {sim['times'][-1]:.2f} days")
    ax = axs[1, 0]
    for p, color in zip(sim['front_polylines'], plt.cm.viridis(np.linspace(.15, .95, len(sim['front_times'])))):
        p = np.vstack([p, p[0]])
        ax.plot(p[:, 0], p[:, 1], color=color, lw=.75)
    _draw_wells(ax, sim)
    _draw_walls(ax, s)
    _style_map(ax, _map_limits(np.concatenate(sim['front_polylines']), s, top_space=True))
    bt = sim['breakthrough_time']
    ax.set_title(f'Fronts through breakthrough ({bt:.2f} days)' if bt is not None else 'Fronts - breakthrough not reached')
    ax.text(.02, .98, f'{n} particles, ordered about their centroid\n'
            f"Every {s['dt_days']*sim['effective_front_stride']:g} days + final front", transform=ax.transAxes,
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
        ax.axhline(sim['capture_target']/n*100, color='0.6', ls=':', lw=1)
    ax.set(xlim=(0, sim['times'][-1]*1.04), ylim=(0, 100), xlabel='Time (days)',
           ylabel='Particle recovery (%)', title=f'Captured particles / {n} x 100')
    ax.grid(alpha=.15)
    suffix = ' - target not reached' if not sim['complete'] else ''
    fig.suptitle(s['name']+suffix, fontsize=15)
    return fig


def _positions_at(sim, time):
    if time == sim['breakthrough_time']:
        return sim['front_polylines'][-1]
    j = np.searchsorted(sim['times'], time)
    if j == 0:
        return sim['position_history'][0]
    if j >= len(sim['times']):
        return sim['position_history'][-1]
    a, b = sim['times'][j-1:j+1]
    fraction = (time-a)/(b-a)
    return sim['position_history'][j-1]*(1-fraction) + sim['position_history'][j]*fraction


def boundary_comparison(sim):
    """Compare front shapes at a common time no later than either breakthrough."""
    if not active_walls(sim['settings']):
        return None, None
    time = sim['breakthrough_time'] if sim['breakthrough_time'] is not None else float(sim['times'][-1])
    free = simulate({**sim['settings'], 'boundary': 'none', 'stop_mode': 'time', 'duration_days': time})
    if free['breakthrough_time'] is not None:
        time = min(time, free['breakthrough_time'])
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    all_points = []
    for run, label, color, style in ((sim, 'Selected no-flow walls', 'tab:blue', '-'),
                                    (free, 'Unbounded (no images)', 'tab:orange', '--')):
        points = order_points_cyclic(_positions_at(run, time))
        all_points.append(points)
        p = np.vstack([points, points[0]])
        ax.plot(p[:, 0], p[:, 1], style, color=color, lw=1.7, label=label)
    _draw_wells(ax, sim)
    _draw_walls(ax, sim['settings'])
    _style_map(ax, _map_limits(np.concatenate(all_points)))
    ax.set_title(f'Fronts at the same elapsed time: {time:.2f} days')
    ax.legend(fontsize=9)
    return fig, time


def animate_results(sim):
    s, n = sim['settings'], sim['settings']['particle_count']
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    paths = [axs[0].plot([], [], lw=.8)[0] for _ in range(n)]
    dots = axs[0].scatter([], [], s=12, color='black')
    for ax in axs[:2]:
        _draw_wells(ax, sim)
        _draw_walls(ax, s)
    path_extent = np.vstack([sim['position_history'].reshape(-1, 2), well_positions(s)])
    _style_map(axs[0], _map_limits(path_extent, s))
    _style_map(axs[1], _map_limits(np.concatenate(sim['front_polylines']), s))
    fronts = []
    for points, color in zip(sim['front_polylines'], plt.cm.viridis(np.linspace(.15, .95, len(sim['front_times'])))):
        p = np.vstack([points, points[0]])
        fronts.append(axs[1].plot(p[:, 0], p[:, 1], color=color, lw=.8, visible=False)[0])
    curve = axs[2].step([], [], where='post', color='tab:orange')[0]
    axs[2].set(xlim=(0, sim['times'][-1]*1.04), ylim=(0, 100), xlabel='Time (days)', ylabel='Particle recovery (%)')
    bt = sim['breakthrough_time']
    marker = axs[2].axvline(bt, color='0.5', ls='--', visible=False) if bt is not None else None
    def update(index):
        time = sim['times'][index]
        for i, line in enumerate(paths):
            p = sim['position_history'][:index+1, i]
            line.set_data(p[:, 0], p[:, 1])
        active = np.isnan(sim['captured_time']) | (sim['captured_time'] > time)
        dots.set_offsets(sim['position_history'][index, active])
        for line, front_time in zip(fronts, sim['front_times']):
            line.set_visible(front_time <= time)
        curve.set_data(*_curve(sim, time))
        frozen = bt is not None and time >= bt
        if marker is not None:
            marker.set_visible(frozen)
        axs[0].set_title(f'Particle paths - {time:.2f} days')
        axs[1].set_title('Fronts frozen at breakthrough' if frozen else 'Front outlines')
        axs[2].set_title(f'{n-int(active.sum())}/{n} captured')
        return paths+fronts+[dots, curve]+([] if marker is None else [marker])
    frames = sorted(set(range(0, len(sim['times']), s['animation_stride'])) | {len(sim['times'])-1})
    return FuncAnimation(fig, update, frames=frames, interval=s['animation_interval_ms'], repeat=False, blit=False)


class Cancelled(Exception):
    pass


def _ask(label, default, parser, valid=lambda value: True, hint='Please enter a valid value.',
         input_fn=input, output_fn=print):
    shown = f'{default:.8g}' if isinstance(default, float) else str(default)
    while True:
        try:
            raw = input_fn(f'{label} [{shown}]: ').strip()
        except (EOFError, KeyboardInterrupt):
            raise Cancelled() from None
        if raw.lower() in ('q', 'quit', 'exit'):
            raise Cancelled()
        try:
            value = default if raw == '' else parser(raw)
            if not valid(value):
                raise ValueError()
            return value
        except (ValueError, OverflowError):
            output_fn(hint)


def collect_settings(input_fn=input, output_fn=print):
    output_fn('\nSTREAMLINE EXPLORER - one injector and one producer')
    output_fn('1. Run book Example 13.0\n2. Customize the example\n0. Exit')
    output_fn('Press Enter to keep a default. Type q at any prompt to cancel.')
    def ask(label, default, parser, valid=lambda value: True, hint='Please enter a valid value.'):
        return _ask(label, default, parser, valid, hint, input_fn, output_fn)
    mode = ask('Choice', 1, int, lambda v: v in (0, 1, 2), 'Choose 1, 2, or 0.')
    if mode == 0:
        raise Cancelled()
    if mode == 1:
        settings = make_settings()
    else:
        settings = make_settings(custom=True)
        finite = lambda v: math.isfinite(v)
        positive = lambda v: math.isfinite(v) and v > 0
        boundaries = {1: 'corner', 2: 'vertical', 3: 'horizontal', 4: 'none'}
        while True:
            output_fn('\nGeometry (feet). Vertical walls keep flow to their RIGHT; horizontal walls keep it ABOVE.')
            output_fn('Boundaries: 1. Two perpendicular walls  2. Vertical wall  3. Horizontal wall  4. None')
            default = next(k for k, v in boundaries.items() if v == settings['boundary'])
            settings['boundary'] = boundaries[ask('Boundary choice', default, int, lambda v: v in boundaries)]
            for axis, label in ((0, 'Vertical wall x'), (1, 'Horizontal wall y')):
                if any(a == axis for a, _ in active_walls(settings)):
                    key = 'boundary_x_ft' if axis == 0 else 'boundary_y_ft'
                    settings[key] = ask(label+' (ft)', settings[key], float, finite, 'Enter a finite coordinate.')
            for key, label in (('injector_x_ft', 'Injector x'), ('injector_y_ft', 'Injector y'),
                               ('producer_x_ft', 'Producer x'), ('producer_y_ft', 'Producer y')):
                settings[key] = ask(label+' (ft)', settings[key], float, finite, 'Enter a finite coordinate.')
            for key, label in (('initial_radius_ft', 'Starting particle radius'), ('capture_radius_ft', 'Producer capture radius')):
                settings[key] = ask(label+' (ft)', settings[key], float, positive, 'Enter a positive radius in feet.')
            try:
                validate_settings(settings)
                break
            except ValueError as error:
                output_fn(f'Geometry needs a correction: {error}\nEnter keeps your last value below.')
        output_fn('\nReservoir and particles')
        settings['rate_bbl_day'] = ask('Injection rate (bbl/day; production has the same magnitude)',
                                       settings['rate_bbl_day'], float, positive, 'Enter a positive rate.')
        settings['thickness_ft'] = ask('Thickness (ft)', settings['thickness_ft'], float, positive, 'Enter a positive thickness.')
        settings['porosity'] = ask('Porosity (fraction; 0.20 means 20%)', settings['porosity'], float,
                                   lambda v: positive(v) and v <= 1, 'Enter a fraction greater than 0 and at most 1.')
        settings['particle_count'] = ask('Number of particles', settings['particle_count'], int, lambda v: v >= 3,
                                         'Enter a whole number of at least 3.')
        output_fn('\nStop condition: 1. Capture percentage  2. Elapsed time')
        stop = ask('Stop choice', 1 if settings['stop_mode'] == 'capture' else 2, int, lambda v: v in (1, 2))
        settings['stop_mode'] = 'capture' if stop == 1 else 'time'
        if stop == 1:
            settings['target_percent'] = ask('Target captured (%)', settings['target_percent'], float,
                                             lambda v: positive(v) and v <= 100, 'Enter a percentage greater than 0 and at most 100.')
        else:
            settings['duration_days'] = ask('Run duration (days)', settings['duration_days'], float, positive,
                                            'Enter a positive duration.')
    answer = ask('Show animation as well as the plots? (y/n)', 'y' if settings['animate'] else 'n', str.lower,
                 lambda v: v in ('y', 'n'), 'Enter y or n.')
    settings['animate'] = answer == 'y'
    validate_settings(settings)
    return settings


def settings_summary(s):
    inj, prod = well_positions(s)
    text = [s['name'], f'Injector: ({inj[0]:g}, {inj[1]:g}) ft; producer: ({prod[0]:g}, {prod[1]:g}) ft',
            f"Equal injection/production rate: {s['rate_bbl_day']:g} bbl/day; thickness: {s['thickness_ft']:g} ft; porosity: {s['porosity']:g}",
            f"Particles: {s['particle_count']}; starting radius: {s['initial_radius_ft']:g} ft; capture radius: {s['capture_radius_ft']:g} ft",
            boundary_description(s)]
    if s['stop_mode'] == 'capture':
        n, count = s['particle_count'], capture_target(s)
        text.append(f"Target: at least {s['target_percent']:.6g}% -> {count}/{n} particles ({count/n*100:.4f}%).")
        text.append(f"If unmet, the run stops and is marked incomplete at {s['capture_time_limit_days']:g} days.")
    else:
        text.append(f"Run for {s['duration_days']:g} days, including if breakthrough has not occurred.")
    return '\n'.join(text)


def load_settings(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 1 or not isinstance(data.get('settings'), dict):
        raise ValueError('Choose a settings.json file saved by this script (schema version 1).')
    return make_settings(**data['settings'])


def save_run(sim, output_root, comparison_time=None):
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    counter = 0
    while True:
        folder = root / (stamp if counter == 0 else f'{stamp}_{counter}')
        try:
            folder.mkdir()
            break
        except FileExistsError:
            counter += 1
    s, n = sim['settings'], sim['settings']['particle_count']
    count = int((~sim['active']).sum())
    result = dict(status=sim['status'], completed_requested_run=sim['complete'],
                  final_time_days=float(sim['times'][-1]), captured_count=count, particle_count=n,
                  recovery_percent=count/n*100, breakthrough_days=sim['breakthrough_time'],
                  recovery_at_breakthrough_percent=sim['breakthrough_percent'],
                  capture_target=sim['capture_target'] if s['stop_mode'] == 'capture' else None,
                  front_times_days=sim['front_times'].tolist(), boundary_comparison_time_days=comparison_time,
                  effective_front_interval_days=s['dt_days']*sim['effective_front_stride'],
                  capture_times_days=[float(t) if np.isfinite(t) else None for t in sim['captured_time']])
    (folder/'settings.json').write_text(json.dumps({'schema_version': 1, 'settings': s}, indent=2)+'\n')
    (folder/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    bt = sim['breakthrough_time']
    lines = [settings_summary(s), '', f"Status: {sim['status']}",
             f"Finished at {sim['times'][-1]:.4f} days; captured {count}/{n} ({count/n*100:.4f}%).",
             'Breakthrough: not reached during this run.' if bt is None else
             f"Breakthrough: {bt:.4f} days; {sim['breakthrough_percent']:.4f}% captured."]
    if not sim['complete']:
        lines.append('The capture target was NOT reached. These are partial results.')
    if comparison_time is not None:
        lines.extend(['', f'Boundary comparison: both fronts shown at {comparison_time:.4f} days.',
                      'Only image wells are removed for the comparison. The selected walls prevent',
                      'flow across them and change the paths/front; the unbounded case may cross',
                      'those lines. This comparison does not measure swept-area efficiency.'])
    lines.extend(['', 'Recovery means the percentage of initial particles captured, not actual oil recovery.',
                  'Forward Euler with smaller local steps and segment/circle capture; times are numerical estimates.',
                  'Front outlines connect all particles in centroid-angle order and stop at breakthrough.',
                  'The complete physical, numerical and animation settings are saved in settings.json.'])
    report = '\n'.join(lines)+'\n'
    (folder/'results.txt').write_text(report)
    return folder, report


def main(argv=None):
    parser = argparse.ArgumentParser(description='One-script streamline explorer. Run without flags for the console menu.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--book', action='store_true', help='Run the book preset without prompts.')
    mode.add_argument('--settings', type=Path, help='Replay a saved settings.json without prompts.')
    parser.add_argument('--no-show', action='store_true', help='Save files without opening plot windows.')
    parser.add_argument('--animate', action='store_true', help='Also display the animation.')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'stream_generalized_output',
                        help='Parent folder; every run gets a new subfolder.')
    args = parser.parse_args(argv)
    try:
        s = load_settings(args.settings) if args.settings else make_settings() if args.book else collect_settings()
        if args.animate:
            s['animate'] = True
        print('\nSelected settings:\n'+settings_summary(s))
        print('\nRunning the simulation...')
        sim = simulate(s)
        print('Building the plots...')
        figure = plot_results(sim)
        comparison, comparison_time = boundary_comparison(sim)
        folder, report = save_run(sim, args.output_dir, comparison_time)
        figure.savefig(folder/'results.png', dpi=170)
        if comparison is not None:
            comparison.savefig(folder/'boundary_comparison.png', dpi=170)
        print('\n'+report)
        print(f'Saved plots, settings and results to: {folder.resolve()}')
        animation = None  # Keep the animation alive while plot windows are open.
        if not args.no_show:
            if s['animate']:
                animation = animate_results(sim)
            plt.show()
        else:
            plt.close('all')
        return 0 if sim['complete'] else 2
    except Cancelled:
        print('\nCancelled.')
        return 0
    except KeyboardInterrupt:
        print('\nStopped by user.')
        return 130
    except (ValueError, RuntimeError, OSError) as error:
        print(f'Unable to run: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
