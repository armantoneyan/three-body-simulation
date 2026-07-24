# Three-Body Simulation: Comparing Numerical Methods

This project simulates the gravitational motion of three bodies and compares
the trajectories produced by three numerical integration methods:

- Euler method
- Midpoint method
- Runge–Kutta method (RK45)

All three methods start from the same initial conditions. The program prints
their final positions and generates an MP4 animation in which their trajectories
can be compared visually.

[Watch the generated trajectory comparison](./three_body_comparison.mp4)

## What the program does

The state of the system contains the three-dimensional positions and momenta of
three bodies. At each time step, the program calculates their mutual
gravitational forces and advances the state independently with Euler, midpoint,
and RK45 integration.

The animation uses the following colors:

- Blue: Euler
- Orange: Midpoint
- Green: RK45

The current initial conditions describe three equal-mass bodies moving in a
plane along a figure-eight trajectory. Although the program uses three spatial
coordinates, all initial `z` coordinates and momenta are zero, so the current
motion is planar.

## Running the simulation

The program requires Python with NumPy, SciPy, and Matplotlib. Saving the
animation also requires FFmpeg.

Run:

```bash
python three_body_simulation.py
```

The program will:

1. Simulate the same system with all three numerical methods.
2. Print the final coordinates calculated by each method.
3. Save the animation as `three_body_comparison.mp4`.

## Changing the initial conditions

The starting configuration is defined by `initial_state` near the top of
`three_body_simulation.py`:

```python
initial_state = np.array([
    -0.97000436, 0.24308753, 0.0,     # Body 1 position: x, y, z
    0.97000436, -0.24308753, 0.0,     # Body 2 position: x, y, z
    0.0, 0.0, 0.0,                    # Body 3 position: x, y, z
    0.4662036850, 0.4323657300, 0.0,  # Body 1 momentum: px, py, pz
    0.4662036850, 0.4323657300, 0.0,  # Body 2 momentum: px, py, pz
    -0.93240737, -0.86473146, 0.0,    # Body 3 momentum: px, py, pz
])
```

The array must always contain 18 values in this order:

```text
x1, y1, z1,
x2, y2, z2,
x3, y3, z3,
px1, py1, pz1,
px2, py2, pz2,
px3, py3, pz3
```

The first nine values are the positions of the three bodies. The final nine
values are their momenta, not their velocities. Momentum is related to velocity
by:

```text
momentum = mass × velocity
```

Because all three masses are currently `1`, the numerical values of momentum
and velocity are identical. If a mass is changed, its momentum should be chosen
with this relationship in mind.

To keep the motion in two dimensions, leave all `z` and `pz` values equal to
zero. Use nonzero values to create a fully three-dimensional configuration.

Avoid placing two bodies at exactly the same initial position. The gravitational
force becomes singular when the distance between two bodies is zero.

## Parameters you can change

### Body masses

```python
m1 = 1
m2 = 1
m3 = 1
```

These values control the masses of the three bodies. The current simulation
uses equal masses.

### Time-step size

```python
h = 0.01
```

`h` is the time-step size. A smaller value generally improves the accuracy of
the Euler and midpoint methods and produces more animation frames, but it also
increases the computation time. A larger value runs faster but can make the
less accurate methods unstable.

### Simulation duration

The simulated interval is set inside `main()`:

```python
t_start = 0
t_end = 2
```

Increase `t_end` to observe the system for longer. A longer interval also
increases the number of calculations and animation frames.

### Output filename

The output filename is supplied to `make_animation()`:

```python
"three_body_comparison.mp4"
```

Change this string to save the animation under another name.

### Plot boundaries

The visible region is controlled inside `make_animation()`:

```python
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_zlim(-2, 2)
```

Increase these limits if bodies leave the visible region. Decrease them to
focus more closely on smaller trajectories.

### Method colors

The `methods` dictionary inside `make_animation()` assigns a color to each
integration method:

```python
"Euler": {"color": "blue"},
"Midpoint": {"color": "orange"},
"RK45": {"color": "green"},
```

These values can be replaced with other Matplotlib color names.

### Trajectory trail

The length and appearance of the fading trails are controlled by:

```python
alphas = np.linspace(0.1, 0.5, 5)
segment_length = 20
```

`alphas` controls the number and opacity of the trail segments.
`segment_length` controls how many frames are shown in each segment.

### Animation speed

The display and saved-video speeds are controlled by:

```python
interval=20
fps=30
```

`interval` is the delay between displayed frames in milliseconds. `fps` is the
number of frames per second in the saved MP4 file.

## Numerical methods

### Euler method

Euler integration estimates the next state using the derivative at the
beginning of the current time step. It is simple and fast, but accumulated
errors can become large.

### Midpoint method

The midpoint method estimates the state halfway through the time step and uses
that midpoint to calculate the full update. It is generally more accurate than
Euler integration for the same time-step size.

### RK45

RK45 is an adaptive Runge–Kutta method provided by SciPy. It controls its
internal step size based on an estimate of the local integration error and acts
as the higher-accuracy reference in this comparison.

## Project background

This simulation originated as a numerical-methods coursework exercise and was
subsequently reorganized, documented, and extended as an independent project.
