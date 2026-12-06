import colorsys
import numpy as np

def swirl_field(nx, ny, nz, h, rms, seed=67, nmodes=8, kmax=3):
    rng = np.random.default_rng(seed)
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    z = (np.arange(nz) + 0.5) / nz
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
    env = (np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)) ** 2

    potential = []
    for _ in range(3):
        a = np.zeros_like(X)
        for _ in range(nmodes):
            k = rng.integers(1, kmax + 1, size=3) * rng.choice([-1, 1], size=3)
            phase = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.5, 1.0) / np.linalg.norm(k)
            a += amp * np.sin(2 * np.pi * (k[0] * X + k[1] * Y + k[2] * Z) + phase)
        potential.append(env * a)
    Ax, Ay, Az = potential

    d = lambda f, axis: np.gradient(f, h, axis=axis)
    u = d(Az, 1) - d(Ay, 0)
    v = d(Ax, 0) - d(Az, 2)
    w = d(Ay, 2) - d(Ax, 1)
    vel = np.stack([u, v, w], axis=-1)
    vel *= rms / np.sqrt((vel ** 2).sum(-1).mean())
    return vel.reshape(-1, 3).astype(np.float32)

def make_scene():
    nx, ny, nz = 64, 32, 64
    num_cells = nx * ny * nz
    h = 0.0625

    radius = 3 * h
    density_ratio1 = 1.0
    density_ratio2 = 1.0
    fluid_density = 1000.0
    volume = 4.0 / 3.0 * np.pi * radius ** 3
    mass1 = density_ratio1 * fluid_density * volume
    net_force1 = (mass1 - fluid_density * volume) * -9.81

    cam_pos = np.array((4.5, 3.0, 3.0), dtype=np.float32)
    cam_target = np.array((0.3, -0.7, 0.0), dtype=np.float32)
    cam_up = np.array((0.0, 1.0, 0.0), dtype=np.float32)

    # swirl_speed = 0.0
    # cell_velocities = swirl_field(nx, ny, nz, h, rms=swirl_speed, kmax=3)
    cell_velocities = np.zeros((num_cells, 3), dtype=np.float32)

    plate_period = 2
    plate_spacing = 0.14
    bright_alpha = 0.085
    dark_rgb = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dark_alpha = 0.004

    idx = np.arange(num_cells)
    ix = idx % nx
    iy = (idx // nx) % ny
    iz = idx // (nx * ny)

    x = (ix + 0.5) * h - 0.5 * nx * h
    y = (iy + 0.5) * h - 0.5 * ny * h
    z = (iz + 0.5) * h - 0.5 * nz * h
    p = np.stack([x, y, z], axis=1).astype(np.float32)

    fwd = cam_target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    cam_right = np.cross(fwd, cam_up)
    cam_right = cam_right / np.linalg.norm(cam_right)

    coord_r = p @ cam_right
    plate_id = np.floor(coord_r / plate_spacing).astype(np.int32)
    bright = (np.mod(plate_id, plate_period) == 0)

    rainbow_hues = np.linspace(0.0, 1.0, 12, endpoint=False, dtype=np.float32)
    hue = rainbow_hues[np.mod(plate_id, len(rainbow_hues))]
    rgb = np.array([
        colorsys.hsv_to_rgb(float(hh), 1.0, 1.0)
        for hh in hue
    ], dtype=np.float32)

    cell_colors = np.zeros((num_cells, 4), dtype=np.float32)
    cell_colors[:, :3] = dark_rgb[None, :]
    cell_colors[:, 3] = dark_alpha
    cell_colors[bright, :3] = np.clip(rgb[bright] * 1.08, 0.0, 1.0)
    cell_colors[bright, 3] = bright_alpha

    return {
        'container_dimensions': (nx, ny, nz),
        'grid_start': (-nx * h / 2, -ny * h / 2, -nz * h / 2),
        'cell_size': (h, h, h),

        'fluid_density': fluid_density,
        'dynamic_viscosity': 0.001,

        'cell_velocities': cell_velocities,
        'cell_colors': cell_colors,

        'fluid_spheres': [
            {
                'center': (-3.0, 0.8, 0.5),
                'radius': radius,
                'velocity': (0.0, 0.0, 0.0),
                'mass': float(mass1),
                'color': (1.0, 0.2, 0.1, 1.0),
            },
        ],

        'initial_sphere_forces': np.array(
            [[40, net_force1, -14]],
            dtype=np.float32,
        ),

        'coupling_iterations': 6,
        'diffusion_iterations': 6,
        'pressure_iterations': 6,
        'substeps': 1,

        'cam_pos': tuple(cam_pos.tolist()),
        'cam_target': tuple(cam_target.tolist()),
        'cam_up': tuple(cam_up.tolist()),
    }
