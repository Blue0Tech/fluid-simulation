import numpy as np
import slangpy as spy
import buffer
import window
import device  # Kept because other project code may use this module.

particle_radius = 3.0
width = 800
height = 600


def _as_float_vector(value, size, field_name):
    """Convert a scene value to a finite-length float tuple."""
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.size != size:
        raise ValueError(
            f"'{field_name}' must contain exactly {size} values; "
            f"got shape {np.asarray(value).shape}."
        )
    return tuple(float(x) for x in result)


def _as_index_array(values, columns, field_name):
    """Convert an optional index list to a contiguous (N, columns) array."""
    array = np.asarray(values, dtype=np.uint32)
    if array.size == 0:
        return np.empty((0, columns), dtype=np.uint32)
    if array.size % columns != 0:
        raise ValueError(
            f"'{field_name}' must contain a multiple of {columns} indices."
        )
    return np.ascontiguousarray(array.reshape(-1, columns))


def _as_float_field(values, count, components, field_name):
    """Convert a flattened or multidimensional vector field to (count, components)."""
    array = np.asarray(values, dtype=np.float32)
    expected_values = count * components

    if array.size != expected_values:
        raise ValueError(
            f"'{field_name}' must contain {count} elements with "
            f"{components} components each ({expected_values} float values); "
            f"got shape {array.shape} ({array.size} values)."
        )

    return np.ascontiguousarray(array.reshape(count, components))


def make_collider_mesh(planes, spheres,
                       collision_mesh=None,
                       plane_size=100.0,
                       sphere_stacks=12,
                       sphere_slices=24):
    """Build a visualization mesh for static plane, sphere, and triangle-mesh colliders."""

    vertices = []
    normals = []
    albedos = []

    def triangle(a, b, c, na, nb, nc, color):
        vertices.extend([a, b, c])
        normals.extend([na, nb, nc])
        albedos.extend([color, color, color])

    # Plane convention: dot(n, x) = d, with unit n.
    # Infinite collision planes are rendered as large finite quads.
    if planes is not None:
        for plane in planes:
            n = np.asarray(plane[:3], dtype=np.float32)
            d = float(plane[3])
            length = np.linalg.norm(n)
            if length == 0.0:
                raise ValueError("A plane collider cannot have a zero normal.")

            center = n * (d / (length * length))
            n = n / length

            # Build an orthogonal frame.
            tmp = (
                np.array([1.0, 0.0, 0.0], dtype=np.float32)
                if abs(n[1]) > 0.9
                else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            )
            u = np.cross(tmp, n)
            u /= np.linalg.norm(u)
            v = np.cross(n, u)

            a = center - plane_size * u - plane_size * v
            b = center + plane_size * u - plane_size * v
            c = center + plane_size * u + plane_size * v
            d = center - plane_size * u + plane_size * v
            gray = np.array([0.2, 0.2, 0.2], dtype=np.float32)

            triangle(a, b, c, n, n, n, gray)
            triangle(a, c, d, n, n, n, gray)

    # Smooth-shaded UV sphere meshes.
    def sphere_normal(theta, phi):
        return np.array([
            np.sin(theta) * np.cos(phi),
            np.cos(theta),
            np.sin(theta) * np.sin(phi),
        ], dtype=np.float32)

    if spheres is not None:
        for sphere in spheres:
            center = np.asarray(sphere[:3], dtype=np.float32)
            radius = float(sphere[3])
            gray = np.array([0.7, 0.5, 0.5], dtype=np.float32)

            for y in range(sphere_stacks):
                t0 = np.pi * y / sphere_stacks
                t1 = np.pi * (y + 1) / sphere_stacks

                for x in range(sphere_slices):
                    p0 = 2.0 * np.pi * x / sphere_slices
                    p1 = 2.0 * np.pi * (x + 1) / sphere_slices

                    n00 = sphere_normal(t0, p0)
                    n01 = sphere_normal(t0, p1)
                    n10 = sphere_normal(t1, p0)
                    n11 = sphere_normal(t1, p1)

                    triangle(
                        center + radius * n00,
                        center + radius * n01,
                        center + radius * n11,
                        n00, n01, n11, gray
                    )
                    triangle(
                        center + radius * n00,
                        center + radius * n11,
                        center + radius * n10,
                        n00, n11, n10, gray
                    )

    # Static triangle meshes.
    if collision_mesh is not None:
        mesh_vertices = collision_mesh['vertices']
        mesh_triangles = collision_mesh['triangles']
        red = np.array([0.7, 0.5, 0.5], dtype=np.float32)
        vertex_normals = collision_mesh['vertex_normals']

        for i, j, k in mesh_triangles:
            a = mesh_vertices[i]
            b = mesh_vertices[j]
            c = mesh_vertices[k]
            triangle(
                a, b, c,
                vertex_normals[i], vertex_normals[j], vertex_normals[k],
                red
            )

    return (
        np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
        np.asarray(normals, dtype=np.float32).reshape(-1, 3),
        np.asarray(albedos, dtype=np.float32).reshape(-1, 3),
    )


class FinalApp:
    def __init__(self, scene):
        """
        Scene fields supported by this application:

        Particle / cloth / rope fields (optional):
            positions: Nx3 float array of particle positions.
            velocities: Nx3 float array of particle velocities.
            inv_masses: N float values, one inverse mass per particle.
            edges: Mx2 integer array of particle connections.
            triangles: Tx3 integer array of cloth triangles.
            cloth_grid_size: (width, height) tuple.
            spacing: (sx, sy) tuple, retained in the scene for the solver.
            show_particles: whether to draw the particle billboards.

        Static collision fields (optional):
            planes: Px4 array; each row is (a, b, c, d) for
                    a*x + b*y + c*z = d.
            spheres: Sx4 array; each row is (x, y, z, radius).
            collision_mesh: dictionary containing vertices, triangles,
                            and vertex_normals.

        Fluid grid fields:
            container_dimensions: (nx, ny, nz).
            grid_start: world-space position of the grid origin.
            cell_size: grid cell dimensions (sx, sy, sz).
            fluid_density: fluid density scalar.
            dynamic_viscosity: dynamic viscosity scalar.
            cell_velocities: (num_cells, 3) float array.
            cell_colors: (num_cells, 4) float array.

        Dynamic fluid sphere fields:
            fluid_spheres: list of dictionaries with center, radius,
                           velocity, mass, and color. Their Slang type is
                           Sphere from final/final_common.slang.

        Solver settings:
            coupling_iterations, diffusion_iterations,
            pressure_iterations, and substeps.

        Camera fields (optional):
            cam_pos, cam_target, cam_up.
        """
        self.device = spy.create_device()

        # Fluid grid metadata and solver settings
        dimensions = scene.get('container_dimensions', (0, 0, 0))
        if len(dimensions) != 3:
            raise ValueError("'container_dimensions' must be (nx, ny, nz).")

        self.container_dimensions = tuple(int(v) for v in dimensions)
        if any(v < 0 for v in self.container_dimensions):
            raise ValueError("'container_dimensions' cannot contain negative values.")

        self.num_cells = int(np.prod(self.container_dimensions, dtype=np.int64))

        self.grid_start = spy.float3(*_as_float_vector(
            scene.get('grid_start', (0.0, 0.0, 0.0)), 3, 'grid_start'
        ))
        self.cell_size = spy.float3(*_as_float_vector(
            scene.get('cell_size', (1.0, 1.0, 1.0)), 3, 'cell_size'
        ))

        self.fluid_density = float(scene.get('fluid_density', 1000.0))
        self.dynamic_viscosity = float(scene.get('dynamic_viscosity', 0.001))

        self.coupling_iterations = int(scene.get('coupling_iterations', 6))
        self.diffusion_iterations = int(scene.get('diffusion_iterations', 6))
        self.pressure_iterations = int(scene.get('pressure_iterations', 20))
        self.substeps = int(scene.get('substeps', 1))

        if self.coupling_iterations < 0:
            raise ValueError("'coupling_iterations' cannot be negative.")
        if self.diffusion_iterations < 0:
            raise ValueError("'diffusion_iterations' cannot be negative.")
        if self.pressure_iterations < 0:
            raise ValueError("'pressure_iterations' cannot be negative.")
        if self.substeps < 1:
            raise ValueError("'substeps' must be at least 1.")

        # Upload the grid velocity and color fields. The scene may provide
        # either flattened arrays (num_cells, channels) or equivalent
        # multidimensional arrays with the same total number of values.
        host_cell_velocities = _as_float_field(
            scene.get('cell_velocities', np.zeros((self.num_cells, 3), dtype=np.float32)),
            self.num_cells,
            3,
            'cell_velocities'
        )
        host_cell_colors = _as_float_field(
            scene.get('cell_colors', np.zeros((self.num_cells, 4), dtype=np.float32)),
            self.num_cells,
            4,
            'cell_colors'
        )

        self.cell_velocities = buffer.structured_typed_buffer_from_numpy(
            self.device,
            host_cell_velocities,
            'float3'
        )
        self.cell_colors = buffer.structured_typed_buffer_from_numpy(
            self.device,
            host_cell_colors,
            'float4'
        )

        # Retain the optional spacing value for code that uses the scene's
        # cloth/grid spacing metadata outside this viewer.
        self.spacing = scene.get('spacing', None)

        # Particle data (optional for fluid-only scenes)
        host_positions = np.asarray(
            scene.get('positions', np.empty((0, 3), dtype=np.float32)),
            dtype=np.float32
        )
        if host_positions.size == 0:
            host_positions = np.empty((0, 3), dtype=np.float32)
        if host_positions.ndim != 2 or host_positions.shape[1] != 3:
            raise ValueError("'positions' must have shape (N, 3).")
        host_positions = np.ascontiguousarray(host_positions)

        self.num_particles = len(host_positions)
        self.positions = buffer.structured_typed_buffer_from_numpy(
            self.device,
            host_positions,
            'float3'
        )

        if 'velocities' in scene:
            host_velocities = np.asarray(scene['velocities'], dtype=np.float32)
            if host_velocities.shape != host_positions.shape:
                raise ValueError("'velocities' must have the same shape as 'positions'.")
            host_velocities = np.ascontiguousarray(host_velocities)
        else:
            host_velocities = np.zeros_like(host_positions)

        self.velocities = buffer.structured_typed_buffer_from_numpy(
            self.device,
            host_velocities,
            'float3'
        )

        if 'inv_masses' in scene:
            host_inv_masses = np.asarray(scene['inv_masses'], dtype=np.float32).reshape(-1)
            if host_inv_masses.size != self.num_particles:
                raise ValueError("'inv_masses' must contain one value per particle.")
            host_inv_masses = np.ascontiguousarray(host_inv_masses)
        else:
            host_inv_masses = np.ones(self.num_particles, dtype=np.float32)

        # inv_masses is one scalar per particle, as described by the scene API.
        self.inv_masses = buffer.structured_typed_buffer_from_numpy(
            self.device,
            host_inv_masses,
            'float'
        )

        # Edges and triangles
        self.num_edges = 0
        self.edges = None
        if 'edges' in scene:
            host_edges = _as_index_array(scene['edges'], 2, 'edges')
            self.num_edges = len(host_edges)
            if self.num_edges > 0:
                self.edges = buffer.structured_typed_buffer_from_numpy(
                    self.device,
                    host_edges,
                    'uint2'
                )

        self.num_triangles = 0
        self.triangles = None
        if 'triangles' in scene:
            host_triangles = _as_index_array(scene['triangles'], 3, 'triangles')
            self.num_triangles = len(host_triangles)
            if self.num_triangles > 0:
                self.triangles = buffer.structured_typed_buffer_from_numpy(
                    self.device,
                    host_triangles,
                    'uint3'
                )

        self.cloth_grid_size = scene.get('cloth_grid_size', None)

        # Static collision geometry
        host_planes = None
        self.num_planes = 0
        if 'planes' in scene:
            raw_planes = np.asarray(scene['planes'], dtype=np.float32)
            if raw_planes.size % 4 != 0:
                raise ValueError("'planes' must have shape (P, 4).")
            host_planes = np.ascontiguousarray(raw_planes.reshape(-1, 4))
            self.num_planes = len(host_planes)
            if self.num_planes > 0:
                self.planes = buffer.structured_typed_buffer_from_numpy(
                    self.device,
                    host_planes,
                    'float4'
                )
            else:
                self.planes = None

        host_spheres = None
        self.num_spheres = 0
        if 'spheres' in scene:
            raw_spheres = np.asarray(scene['spheres'], dtype=np.float32)
            if raw_spheres.size % 4 != 0:
                raise ValueError("'spheres' must have shape (S, 4).")
            host_spheres = np.ascontiguousarray(raw_spheres.reshape(-1, 4))
            self.num_spheres = len(host_spheres)
            if self.num_spheres > 0:
                self.spheres = buffer.structured_typed_buffer_from_numpy(
                    self.device,
                    host_spheres,
                    'float4'
                )
            else:
                self.spheres = None

        # Dynamic fluid spheres use the custom Slang Sphere type, not float4.
        self.num_fluid_spheres = 0
        self.fluid_spheres = None
        self.common_module = None

        fluid_sphere_values = scene.get('fluid_spheres', [])
        self.num_fluid_spheres = len(fluid_sphere_values)

        if self.num_fluid_spheres > 0:
            # Keep the module on self so the reflected Slang type remains
            # alive for the lifetime of this application.
            self.common_module = spy.Module.load_from_file(
                self.device,
                'final/final_common.slang'
            )

            host_fluid_spheres = []
            for index, sphere in enumerate(fluid_sphere_values):
                required_fields = ('center', 'radius', 'velocity', 'mass', 'color')
                missing = [key for key in required_fields if key not in sphere]
                if missing:
                    raise ValueError(
                        f"fluid_spheres[{index}] is missing fields: {', '.join(missing)}"
                    )

                center = _as_float_vector(sphere['center'], 3, f'fluid_spheres[{index}].center')
                velocity = _as_float_vector(sphere['velocity'], 3, f'fluid_spheres[{index}].velocity')
                color = _as_float_vector(sphere['color'], 4, f'fluid_spheres[{index}].color')

                host_fluid_spheres.append({
                    'center': spy.float3(*center),
                    'radius': float(sphere['radius']),
                    'velocity': spy.float3(*velocity),
                    'mass': float(sphere['mass']),
                    'color': spy.float4(*color),
                })

            self.fluid_spheres = buffer.create_structured_buffer(
                self.device,
                self.common_module.Sphere,
                host_fluid_spheres
            )

        # Build the visualization mesh for static colliders
        static_positions, static_normals, static_albedos = make_collider_mesh(
            host_planes,
            host_spheres,
            scene.get('collision_mesh', None)
        )

        self.num_static_vertices = len(static_positions)
        self.static_positions = None
        self.static_normals = None
        self.static_albedos = None

        if self.num_static_vertices > 0:
            self.static_positions = buffer.structured_typed_buffer_from_numpy(
                self.device,
                static_positions,
                'float3'
            )
            self.static_normals = buffer.structured_typed_buffer_from_numpy(
                self.device,
                static_normals,
                'float3'
            )
            self.static_albedos = buffer.structured_typed_buffer_from_numpy(
                self.device,
                static_albedos,
                'float3'
            )

        # Render targets
        self.color_image = self.device.create_texture(
            width=width,
            height=height,
            format=spy.Format.rgba32_float,
            usage=(
                spy.TextureUsage.render_target |
                spy.TextureUsage.shader_resource |
                spy.TextureUsage.copy_source
            ),
        )
        self.depth_image = self.device.create_texture(
            width=width,
            height=height,
            format=spy.Format.d32_float,
            usage=spy.TextureUsage.depth_stencil,
        )

        self.color_view = self.color_image.create_view()
        self.depth_view = self.depth_image.create_view()

        targets = [spy.ColorTargetDesc({'format': self.color_image.format})]
        depth_stencil = spy.DepthStencilDesc({
            'format': spy.Format.d32_float,
            'depth_test_enable': True,
            'depth_write_enable': True,
            'depth_func': spy.ComparisonFunc.less,
        })
        rasterizer = spy.RasterizerDesc({'cull_mode': spy.CullMode.none})

        # Rendering pipelines
        self.show_particles = scene.get('show_particles', False)

        def pipeline(vertex_name, fragment_name, topology):
            program = self.device.load_program(
                'final/final_viewer.slang',
                [vertex_name, fragment_name]
            )
            return self.device.create_render_pipeline(
                program=program,
                input_layout=None,
                primitive_topology=topology,
                targets=targets,
                depth_stencil=depth_stencil,
                rasterizer=rasterizer
            )

        self.static_pipeline = (
            pipeline(
                'static_vertex_main',
                'surface_fragment_main',
                spy.PrimitiveTopology.triangle_list
            )
            if self.num_static_vertices > 0 else None
        )

        self.particle_pipeline = (
            pipeline(
                'particle_vertex_main',
                'particle_fragment_main',
                spy.PrimitiveTopology.triangle_list
            )
            if self.show_particles else None
        )

        self.line_pipeline = (
            pipeline(
                'line_vertex_main',
                'line_fragment_main',
                spy.PrimitiveTopology.line_list
            )
            if self.num_edges > 0 else None
        )

        self.cloth_pipeline = (
            pipeline(
                'cloth_vertex_main',
                'surface_fragment_main',
                spy.PrimitiveTopology.triangle_list
            )
            if self.num_triangles > 0 else None
        )

        # Render pass description
        self.render_pass_desc = spy.RenderPassDesc({
            'color_attachments': [spy.RenderPassColorAttachment({
                'view': self.color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(0.2, 0.2, 0.5, 1.0),
            })],
            'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
                'view': self.depth_view,
                'depth_load_op': spy.LoadOp.clear,
                'depth_store_op': spy.StoreOp.dont_care,
                'depth_clear_value': 1.0,
            }),
        })

        # Camera
        s = 0.6
        aspect = width / height
        z_near = 0.1

        projection = np.array([
            [1.0 / (s * aspect), 0.0, 0.0, 0.0],
            [0.0, 1.0 / s, 0.0, 0.0],
            [0.0, 0.0, -1.0, -z_near],
            [0.0, 0.0, -1.0, 0.0],
        ], dtype=np.float32)

        cam_pos = np.asarray(
            scene.get('cam_pos', (0, 0, 0)),
            dtype=np.float32
        )
        cam_target = np.asarray(
            scene.get('cam_target', (0, 0, -1)),
            dtype=np.float32
        )
        cam_up = np.asarray(
            scene.get('cam_up', (0, 1, 0)),
            dtype=np.float32
        )

        z = cam_pos - cam_target
        z_length = np.linalg.norm(z)
        if z_length == 0.0:
            raise ValueError("'cam_pos' and 'cam_target' must be different points.")
        z /= z_length

        x = np.cross(cam_up, z)
        x_length = np.linalg.norm(x)
        if x_length == 0.0:
            raise ValueError("'cam_up' must not be parallel to the viewing direction.")
        x /= x_length
        y = np.cross(z, x)

        # Direct inverse of the camera-to-world matrix.
        view = np.eye(4, dtype=np.float32)
        view[0, :3] = x
        view[1, :3] = y
        view[2, :3] = z
        view[:3, 3] = -view[:3, :3] @ cam_pos

        self.MVP = spy.float4x4(projection @ view)

        # Render state
        self.render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(width, height)],
            'scissor_rects': [spy.ScissorRect.from_size(width, height)],
        })

    def draw(self, command_encoder):
        render_pass = command_encoder.begin_render_pass(self.render_pass_desc)

        def bind(pipeline_object):
            root = render_pass.bind_pipeline(pipeline_object)
            cursor = spy.ShaderCursor(root)
            cursor.find_field('MVP').write(self.MVP)
            return cursor

        render_pass.set_render_state(self.render_state)

        # Draw static collider geometry.
        if self.static_pipeline is not None:
            cursor = bind(self.static_pipeline)
            cursor.find_field('static_positions').write(self.static_positions)
            cursor.find_field('static_normals').write(self.static_normals)
            cursor.find_field('static_albedos').write(self.static_albedos)
            render_pass.draw(spy.DrawArguments({
                'vertex_count': self.num_static_vertices,
                'instance_count': 1,
            }))

        # Draw cloth.
        if self.cloth_pipeline is not None:
            cursor = bind(self.cloth_pipeline)
            cursor.find_field('positions').write(self.positions)
            cursor.find_field('triangles').write(self.triangles)
            cursor.find_field('cloth_grid_width').write(self.cloth_grid_size[0])
            cursor.find_field('cloth_grid_height').write(self.cloth_grid_size[1])
            render_pass.draw(spy.DrawArguments({
                'vertex_count': 3 * self.num_triangles,
                'instance_count': 1,
            }))

        # Draw lines.
        if self.line_pipeline is not None:
            cursor = bind(self.line_pipeline)
            cursor.find_field('positions').write(self.positions)
            cursor.find_field('edges').write(self.edges)
            render_pass.draw(spy.DrawArguments({
                'vertex_count': 2,
                'instance_count': self.num_edges,
            }))

        # Draw particles.
        if self.particle_pipeline is not None:
            cursor = bind(self.particle_pipeline)
            cursor.find_field('positions').write(self.positions)
            cursor.find_field('viewport_size').write(spy.float2(width, height))
            cursor.find_field('particle_radius').write(particle_radius)
            render_pass.draw(spy.DrawArguments({
                'vertex_count': 6,
                'instance_count': self.num_particles,
            }))

        render_pass.end()

    def run(self, step=None):
        """Run the viewer; call the supplied simulation step once per substep."""
        running = False
        viewer = window.App(self.device, self.color_image)

        def on_keyboard_event(event):
            nonlocal running
            if event.key == spy.KeyCode.space and event.is_key_press():
                running = not running

        viewer.window.on_keyboard_event = on_keyboard_event

        def render(command_encoder, vars, img):
            nonlocal running
            if running and step is not None:
                for _ in range(self.substeps):
                    step(command_encoder)
            self.draw(command_encoder)

        viewer.run({}, render)
