# Examples

The repository includes executable examples in the `examples/` directory.

## Four-bar

`examples/four_bar.py` demonstrates position solving and animation for a
classical four-bar linkage.

`examples/four_bar_analysis.py` adds angular velocity, angular acceleration,
and coupler-point differential kinematics.

## Slider-crank

`examples/slider_crank.py` demonstrates a crank-slider mechanism.

`examples/slider_crank_analysis.py` shows differential analysis and also
demonstrates prescribing the prismatic coordinate instead of the crank angle.

`examples/slider_crank_analysis_comparison.py` compares Kimech against an
independent closed-form slider-crank solution.

## Generalized constraints (0.8.0)

Run any script from the repository root after installing the checkout. The new scripts use NumPy analytical checks and do not require a graphical backend; each exposes an `analyze()` function returning the solution for further queries and visualization.

| Script in examples/ | Model and verification |
|---|---|
| `reduced_four_bar.py` | Distance represents the coupler span; circle intersection and differential distance checks. |
| `scotch_yoke.py` | Crank pin in a translating guide; `analyze(decomposed=True)` replaces the prismatic joint with point-on-line plus relative angle. |
| `rotating_slot.py` | Crank pin on rotating slotted lever; analytical output angle, speed and acceleration. |
| `coordinate_coupling.py` | Ideal gear, rack-and-pinion and coupled translations; `analyze("RR")`, `"RP"`, `"PR"` or `"PP"`. |
| `mixed_constraints.py` | Two independent drivers, 12 coordinates, 10 permanent equations, all four new constraint types. |

```bash
python examples/reduced_four_bar.py
python examples/scotch_yoke.py
python examples/rotating_slot.py
python examples/coordinate_coupling.py
python examples/mixed_constraints.py
```

For plots or animations, use the returned `solution` rather than building a second model:

```python
import runpy
from kimech.visualization import plot, animate

example = runpy.run_path("examples/scotch_yoke.py")
solution = example["analyze"]()
fig, ax = plot(solution[10])
animation = animate(solution, fps=20)
```

## Google Colab

Use a fresh runtime so Python does not reuse a previously imported package. Before release, select the integration branch only once the examples have been merged into it. After publication, the default repository branch contains the examples for the published version (use a release checkout for reproducibility).

```python
# Colab cell: clone the 0.8.0 integration branch before release.
!git clone --depth 1 --branch release/0.8.0 https://github.com/JorgeDeLosSantos/kimech.git /content/kimech
%pip install -e "/content/kimech[viz]"
```

```python
# Next cell: execute the checks and display a short animation.
import runpy
from IPython.display import HTML
from kimech.visualization import plot, animate

example = runpy.run_path("/content/kimech/examples/mixed_constraints.py")
solution = example["analyze"]()
print(solution.diagnostics.summary())
fig, ax = plot(solution[0])
animation = animate(solution[::3], fps=10)
HTML(animation.to_jshtml())
```

The examples verify analytical results when executed; the animation is a schematic view, not a contact or transmission simulation. To run another example, replace the script path and pass the documented optional arguments to `analyze`.

## More demanding studies

The `playground/` directory contains larger mechanisms and numerical studies,
including Whitworth, Watt six-bar, Klann, Theo Jansen, scale robustness,
singularity diagnostics, and branch-continuity experiments. These are valuable
engineering studies but are intentionally separate from the compact public
user guide.

## Multi-DOF serial 2R

`examples/serial_two_revolute.py` demonstrates two revolute drivers,
aligned input histories, and analytic checks of the end-effector's position,
velocity, and acceleration.

The [theory-to-API workflow](kinematic-analysis.md) and
[visual conventions](visualization.md) explain the underlying equations and
how fixed ground supports are drawn.
