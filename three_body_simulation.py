import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.animation as animation

m1 = 1
m2 = 1
m3 = 1
h = 0.01

initial_state = np.array([
    -0.97000436, 0.24308753, 0.0,     # x1 y1 z1
    0.97000436, -0.24308753, 0.0,    # x2 y2 z2
    0.0, 0.0, 0.0,                    # x3 y3 z3
    0.4662036850, 0.4323657300, 0.0,  # px1, py1 pz1
    0.4662036850, 0.4323657300, 0.0,  # px2 py2 pz2
    -0.93240737, -0.86473146, 0.0     # px3 py3 pz3
])


def equations_of_motion(t, state):
    """Calculate the time derivatives for the three-body system.

    The state contains the positions and momenta of three bodies.
    The returned array contains their velocities and rates of
    change of momentum.
    """
    # Positions
    x1 = state[0]
    y1 = state[1]
    z1 = state[2]
    
    x2 = state[3]
    y2 = state[4]
    z2 = state[5]
    
    x3 = state[6]
    y3 = state[7]
    z3 = state[8]
    
    # Velocities
    x1d = 1/m1 * state[9]
    y1d = 1/m1 * state[10]
    z1d = 1/m1 * state[11]
    
    x2d = 1/m2 * state[12]
    y2d = 1/m2 * state[13]
    z2d = 1/m2 * state[14]
    
    x3d = 1/m3 * state[15]
    y3d = 1/m3 * state[16]
    z3d = 1/m3 * state[17]
    
    # Forces
    common12 = m1*m2 * ((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)**(-3/2)  
    common13 = m1*m3 * ((x1-x3)**2 + (y1-y3)**2 + (z1-z3)**2)**(-3/2) 
    common32 = m3*m2 * ((x3-x2)**2 + (y3-y2)**2 + (z3-z2)**2)**(-3/2)
    
    p1xd = (x2-x1) * common12 + (x3-x1) * common13
    p1yd = (y2-y1) * common12 + (y3-y1) * common13
    p1zd = (z2-z1) * common12 + (z3-z1) * common13
    
    p2xd = (x1-x2) * common12 + (x3-x2) * common32
    p2yd = (y1-y2) * common12 + (y3-y2) * common32
    p2zd = (z1-z2) * common12 + (z3-z2) * common32
    
    p3xd = (x1-x3) * common13 + (x2-x3) * common32
    p3yd = (y1-y3) * common13 + (y2-y3) * common32
    p3zd = (z1-z3) * common13 + (z2-z3) * common32
    
    return np.array([
        x1d, y1d, z1d, 
        x2d, y2d, z2d, 
        x3d, y3d, z3d, 
        p1xd, p1yd, p1zd, 
        p2xd, p2yd, p2zd, 
        p3xd, p3yd, p3zd
    ])

def euler_step(state, t, h):
    """Advance the system by one time step using the Euler method."""
    state_vector = state + h * equations_of_motion(t, state)
    return state_vector


def midpoint_step(state, t, h):
    """Advance the system by one time step using the midpoint method."""
    midpoint_state = state + h/2 * equations_of_motion(t, state)
    state_vector = state + h * equations_of_motion(t + h/2, midpoint_state)
    return state_vector


def rk45_step(state, t, h):
    """Advance the system by one time step using SciPy's RK45 solver."""
    sol = solve_ivp(
        equations_of_motion,
        (t, t + h),
        state,
        method="RK45",
        t_eval=[t + h],
    )
    return sol.y[:, -1]  # Return the last state after the step


def simulate_trajectories(t_start, t_end, state, h):
    """Simulate the three-body system using three numerical methods.

    Returns the body positions calculated with Euler, midpoint,
    and RK45 integration.
    """
    # Calculate the number of simulation steps.
    num_steps = int(np.round((t_end - t_start) / h)) + 1
    
    # Create an independent state for each integration method.
    state_simple = state.copy()
    state_midpoint = state.copy()
    state_rk45 = state.copy()
    
    # Store coordinates as (time step, body, spatial coordinate).
    history_simple = np.zeros((num_steps, 3, 3))
    history_midpoint = np.zeros((num_steps, 3, 3))
    history_rk45 = np.zeros((num_steps, 3, 3))
    for i in range(num_steps):
        history_simple[i, 0, :] = state_simple[0:3] 
        history_simple[i, 1, :] = state_simple[3:6]
        history_simple[i, 2, :] = state_simple[6:9]
        
        history_midpoint[i, 0, :] = state_midpoint[0:3]
        history_midpoint[i, 1, :] = state_midpoint[3:6]
        history_midpoint[i, 2, :] = state_midpoint[6:9]
        
        history_rk45[i, 0, :] = state_rk45[0:3]
        history_rk45[i, 1, :] = state_rk45[3:6]
        history_rk45[i, 2, :] = state_rk45[6:9]

        if i == num_steps - 1:
            break

        current_time = t_start + i * h
        state_simple = euler_step(state_simple, current_time, h)
        state_midpoint = midpoint_step(state_midpoint, current_time, h)
        state_rk45 = rk45_step(state_rk45, current_time, h)

    return history_simple, history_midpoint, history_rk45


def make_animation(filename, euler_data, midpoint_data, rk45_data):
    """Create and save an animation comparing the three methods."""
    # Store the data and plotting properties for each integration method.
    methods = {
        "Euler": {
            "data": euler_data,
            "color": "blue",
        },
        "Midpoint": {
            "data": midpoint_data,
            "color": "orange",
        },
        "RK45": {
            "data": rk45_data,
            "color": "green",
        },
    }
    
    # Set up the animation canvas.
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim(-2, 2) 
    ax.set_ylim(-2, 2)
    ax.set_zlim(-2, 2)
    ax.set_title("Three-Body Trajectories: Numerical Method Comparison")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    
    # Uncomment if the plot proportions look distorted.
    # ax.set_aspect('equal')
    
    # Create the body markers and trajectory segments for each method.
    for name, info in methods.items():
        color = info["color"]
        methods[name]["bodies"], = ax.plot(
            [],
            [],
            [],
            marker="o",
            linestyle="none",
            color=color,
            label=name,
        )
        
        methods[name]["trajectory1"] = []
        methods[name]["trajectory2"] = []
        methods[name]["trajectory3"] = []
    
        alphas = np.linspace(0.1, 0.5, 5)
    
        # Divide each body's trajectory into segments with increasing opacity.
        for alpha in alphas:
            line1, = ax.plot([], [], [], linestyle="-", color=color, alpha=alpha)
            line2, = ax.plot([], [], [], linestyle="-", color=color, alpha=alpha)
            line3, = ax.plot([], [], [], linestyle="-", color=color, alpha=alpha)
            
            methods[name]["trajectory1"].append(line1)
            methods[name]["trajectory2"].append(line2)
            methods[name]["trajectory3"].append(line3)

    ax.legend(loc="upper right")
    
    def update(frame):
        updated_actors = []

        trajectory_keys = ["trajectory1", "trajectory2", "trajectory3"]
        segment_length = 20

        for name, info in methods.items():
            dataset = info["data"]
            
            # Update the positions of the three point masses.
            info["bodies"].set_data_3d(
                dataset[frame, :, 0],
                dataset[frame, :, 1],
                dataset[frame, :, 2]
                )

            updated_actors.append(info["bodies"])
            
            number_of_segments = len(info["trajectory1"])
            
            for particle_index, trajectory_key in enumerate(trajectory_keys):
                for segment_index in range(number_of_segments):
                    end = frame - (number_of_segments - 1 - segment_index) * segment_length
                    start = end - segment_length
                    
                    start = max(0, start)
                    end = max(0, end)
                    
                    line = info[trajectory_key][segment_index]
                    
                    if end <= start:
                        line.set_data_3d([], [], [])
                    else:
                        line.set_data_3d(
                            dataset[start:end, particle_index, 0],
                            dataset[start:end, particle_index, 1],
                            dataset[start:end, particle_index, 2]
                                )
                            
                    updated_actors.append(line)

        return updated_actors

    visuals = animation.FuncAnimation(
        fig,
        update,
        frames=len(euler_data),
        interval=20,
        blit=False,
    )
    visuals.save(filename, writer="ffmpeg", fps=30)
    return visuals


def main():
    """Run the simulation, display its final state, and save the animation."""
    t_start = 0
    t_end = 2

    # Simulate the same initial conditions with three integration methods.
    simple_trajectory, midpoint_trajectory, rk45_trajectory = simulate_trajectories(
        t_start,
        t_end,
        initial_state,
        h,
    )

    # Extract and display the final coordinates.
    final_coordinates = [
        simple_trajectory[-1, :, :],
        midpoint_trajectory[-1, :, :],
        rk45_trajectory[-1, :, :],
    ]
    print(final_coordinates)

    make_animation(
        "three_body_comparison.mp4",
        simple_trajectory,
        midpoint_trajectory,
        rk45_trajectory,
    )


if __name__ == "__main__":
    main()
