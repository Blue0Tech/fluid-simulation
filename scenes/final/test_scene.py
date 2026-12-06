import numpy as np


def make_scene():
    nx, ny, nz = 64, 32, 64
    num_cells = nx * ny * nz

    return {
        'container_dimensions': (nx, ny, nz),
        'grid_start': (-1.6, -0.8, -1.6),
        'cell_size': (0.05, 0.05, 0.05),

        'fluid_density': 1000.0,
        'dynamic_viscosity': 0.001,

        'cell_velocities': np.zeros(
            (num_cells, 3), dtype=np.float32
        ),
        'cell_colors': np.zeros(
            (num_cells, 4), dtype=np.float32
        ),

        'fluid_spheres': [
            {
                'center': (0.0, 0.2, 0.0),
                'radius': 0.2,
                'velocity': (0.0, 0.0, 0.0),
                'mass': 1.0,
                'color': (1.0, 0.2, 0.1, 1.0),
            },
        ],

        'coupling_iterations': 6,
        'diffusion_iterations': 6,
        'pressure_iterations': 20,
        'substeps': 1,

        'cam_pos': (4.5, 3.0, 5.0),
        'cam_target': (0.0, 0.0, 0.0),
        'cam_up': (0.0, 1.0, 0.0),
    }