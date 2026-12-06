import numpy as np
import slangpy as spy
import buffer
import window
import device
import runpy
from . import final_app
from . import bvh
from . import record
import math

FRAME_DT = 1.0 / 60.0

def run_final(app, step, args):
    output = getattr(args, 'output', None)
    if output is None:
        app.run(step)
    else:
        record.record_final(
            app, step, output,
            duration=getattr(args, 'duration', 5.0),
            fps=getattr(args, 'fps', 30),
            dt=FRAME_DT)

def load_scene(args):
    module = runpy.run_path(args.scene)
    scene = module['make_scene']()
    return scene

def render_final(args):

    scene = load_scene(args)

    # allow FinalApp to run without particle positions
    app_scene = dict(scene)
    if 'positions' not in app_scene:
        app_scene['positions'] = np.zeros((1, 3), dtype=np.float32)
        app_scene['show_particles'] = False

    app = final_app.FinalApp(app_scene)

    # load compute shaders
    predict_ss = device.load_compute_shader(app.device, 'final/predict_ss.slang', 'predict_ss')
    combine_forces = device.load_compute_shader(app.device, 'final/predict_ss.slang', 'combine_forces')
    get_bounds = device.load_compute_shader(app.device, 'final/get_bounds.slang', 'get_bounds')
    clear_cell_blocked = device.load_compute_shader(app.device, 'final/get_bounds.slang', 'clear_cell_blocked')
    apply_forces = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'apply_forces')
    diffuse_velocity = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'diffuse_velocity')
    calc_divergence = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'calc_divergence')
    pressure_jacobi = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'pressure_jacobi')
    correct_velocity = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'correct_velocity')
    advect_velocity = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'advect_velocity')
    get_forces = device.load_compute_shader(app.device, 'final/get_forces.slang', 'get_forces')
    get_colors = device.load_compute_shader(app.device, 'final/get_colors.slang', 'get_colors')
    paint_cols = device.load_compute_shader(app.device, 'final/paint_cols.slang', 'paint_cols')

    # scene parameters
    nx, ny, nz = scene['container_dimensions']
    container_dimensions = spy.uint3(nx, ny, nz)
    grid_start = spy.float3(*scene['grid_start'])
    cell_size = spy.float3(*scene['cell_size'])
    num_cells = nx * ny * nz
    num_spheres = len(scene['fluid_spheres'])
    bounds_min = grid_start
    bounds_max = spy.float3(
        scene['grid_start'][0] + nx * scene['cell_size'][0],
        scene['grid_start'][1] + ny * scene['cell_size'][1],
        scene['grid_start'][2] + nz * scene['cell_size'][2])
    fluid_density = float(scene['fluid_density'])
    dynamic_viscosity = float(scene['dynamic_viscosity'])
    dt = FRAME_DT / scene.get('substeps', 1)
    substeps = int(scene.get('substeps', 1))
    coupling_iterations = int(scene.get('coupling_iterations', 6))
    diffusion_iterations = int(scene.get('diffusion_iterations', 6))
    pressure_iterations = int(scene.get('pressure_iterations', 20))

    # create initial structured sphere buffers
    sphere_type = predict_ss.module.Sphere

    sphere_tensors = []
    def make_sphere_buffer():
        sphere_tensor = spy.Tensor.empty(
            app.device,
            shape=(num_spheres,),
            dtype=sphere_type
        )
        cursor = sphere_tensor.cursor()
        for i, s in enumerate(scene['fluid_spheres']):
            cursor[i].write({
                'center': spy.float3(*s['center']),
                'radius': float(s['radius']),
                'velocity': spy.float3(*s['velocity']),
                'mass': float(s['mass']),
                'color': spy.float4(*s['color'])
            })
        cursor.apply()
        sphere_tensors.append(sphere_tensor)
        return sphere_tensor.storage

    spheres_ss0 = make_sphere_buffer()
    spheres_ss1 = make_sphere_buffer()

    # initialise external sphere forces
    if scene.get('initial_sphere_forces') is not None:
        external_force_data = np.ascontiguousarray(scene['initial_sphere_forces'], dtype=np.float32)
    else:
        gravity = np.asarray(scene.get('gravity', (0.0, -9.81, 0.0)), dtype=np.float32)
        masses = np.asarray([s['mass'] for s in scene['fluid_spheres']], dtype=np.float32)
        external_force_data = masses[:, None] * gravity[None, :]

    external_forces = buffer.structured_typed_buffer_from_numpy(app.device, external_force_data, 'float3')
    zero_sphere_forces = np.zeros((num_spheres, 3), dtype=np.float32)
    fluid_forces = buffer.structured_typed_buffer_from_numpy(app.device, zero_sphere_forces.copy(), 'float3')
    total_forces = buffer.structured_typed_buffer_from_numpy(app.device, external_force_data.copy(), 'float3')

    # initialise fluid velocity buffers
    initial_velocities = np.ascontiguousarray(scene['cell_velocities'], dtype=np.float32)
    zero_velocities = np.zeros((num_cells, 3), dtype=np.float32)

    cell_velocities_0 = buffer.structured_typed_buffer_from_numpy(app.device, initial_velocities, 'float3')
    cell_velocities_1 = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')

    velocity_after_forces = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')
    diffusion_a = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')
    diffusion_b = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')
    velocity_corrected = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')
    velocity_advected = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')
    velocity_temporary = buffer.structured_typed_buffer_from_numpy(app.device, zero_velocities.copy(), 'float3')

    # initialise pressure and divergence buffers
    zero_scalars = np.zeros(num_cells, dtype=np.float32)
    cell_divergence = buffer.structured_typed_buffer_from_numpy(app.device, zero_scalars.copy(), 'float')
    pressure_a = buffer.structured_typed_buffer_from_numpy(app.device, zero_scalars.copy(), 'float')
    pressure_b = buffer.structured_typed_buffer_from_numpy(app.device, zero_scalars.copy(), 'float')

    # initialise solid boundary buffers
    empty_blocked = np.full(num_cells, -1, dtype=np.int32)
    cell_blocked_old = buffer.structured_typed_buffer_from_numpy(app.device, empty_blocked.copy(), 'int')
    cell_blocked = buffer.structured_typed_buffer_from_numpy(app.device, empty_blocked.copy(), 'int')

    # initialise cell colour buffers
    initial_colors = np.ascontiguousarray(scene.get('cell_colors', np.zeros((num_cells, 4), dtype=np.float32)), dtype=np.float32)
    cell_colors_0 = buffer.structured_typed_buffer_from_numpy(app.device, initial_colors, 'float4')
    cell_colors_1 = buffer.structured_typed_buffer_from_numpy(app.device, np.zeros((num_cells, 4), dtype=np.float32), 'float4')

    # rebuild solid boundaries from a sphere state
    def build_bounds(command_encoder, sphere_states, blocked_buffer):
        clear_cell_blocked.kernel.dispatch(
            thread_count=[num_cells, 1, 1],
            command_encoder=command_encoder,
            numCells=num_cells,
            cellBlocked=blocked_buffer)
        command_encoder.global_barrier()

        if num_spheres > 0:
            get_bounds.kernel.dispatch(
                thread_count=[num_spheres, 1, 1],
                command_encoder=command_encoder,
                containerDimensions=container_dimensions,
                gridStart=grid_start,
                cellSize=cell_size,
                numSpheres=num_spheres,
                spheres=sphere_states,
                cellBlocked=blocked_buffer)
            command_encoder.global_barrier()

    # solve one fluid prediction using a particular solid state
    def predict_fs(command_encoder, velocity_in, velocity_out, blocked_buffer, sphere_states):

        # apply forces (just gravity)
        apply_forces.kernel.dispatch(
            thread_count=[nx, ny, nz],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            cellVels=velocity_in,
            cellBlocked=blocked_buffer,
            numSpheres=num_spheres,
            spheres=sphere_states,
            dt=dt,
            cellVelsOut=velocity_after_forces)
        command_encoder.global_barrier()

        # diffuse velocity (a few times, alternate velocity buffers)
        velocity_src = velocity_after_forces
        velocity_dst = diffusion_a
        for _ in range(diffusion_iterations):
            diffuse_velocity.kernel.dispatch(
                thread_count=[nx, ny, nz],
                command_encoder=command_encoder,
                containerDimensions=container_dimensions,
                gridStart=grid_start,
                cellSize=cell_size,
                cellVelocitiesBase=velocity_after_forces,
                cellVelocitiesIter=velocity_src,
                cellBlocked=blocked_buffer,
                spheres=sphere_states,
                fluidDensity=fluid_density,
                dynamicViscosity=dynamic_viscosity,
                dt=dt,
                cellVelocitiesOut=velocity_dst)
            command_encoder.global_barrier()
            velocity_src = velocity_dst
            velocity_dst = diffusion_b if velocity_dst is diffusion_a else diffusion_a

        # calculate divergence
        calc_divergence.kernel.dispatch(
            thread_count=[nx, ny, nz],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            gridStart=grid_start,
            cellSize=cell_size,
            cellVelocitiesIn=velocity_src,
            cellBlocked=blocked_buffer,
            spheres=sphere_states,
            cellDivergenceOut=cell_divergence,
            cellPressuresOut=pressure_a)
        command_encoder.global_barrier()

        # jacobi iteration for pressure
        pressure_src, pressure_dst = pressure_a, pressure_b
        for _ in range(pressure_iterations):
            pressure_jacobi.kernel.dispatch(
                thread_count=[nx, ny, nz],
                command_encoder=command_encoder,
                containerDimensions=container_dimensions,
                cellSize=cell_size,
                cellDivergence=cell_divergence,
                cellPressuresIn=pressure_src,
                cellBlocked=blocked_buffer,
                cellPressuresOut=pressure_dst)
            command_encoder.global_barrier()
            pressure_src, pressure_dst = pressure_dst, pressure_src

        # correct velocity with pressure
        correct_velocity.kernel.dispatch(
            thread_count=[nx, ny, nz],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            cellSize=cell_size,
            cellVelocitiesIn=velocity_src,
            cellPressures=pressure_src,
            cellBlocked=blocked_buffer,
            numSpheres=num_spheres,
            spheres=sphere_states,
            cellVelocitiesOut=velocity_corrected)
        command_encoder.global_barrier()

        # advect velocity with itself
        advect_velocity.kernel.dispatch(
            thread_count=[nx, ny, nz],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            gridStart=grid_start,
            cellSize=cell_size,
            cellVelocitiesIn=velocity_corrected,
            cellBlocked=blocked_buffer,
            spheres=sphere_states,
            dt=dt,
            cellVelocitiesOut=velocity_advected)
        command_encoder.global_barrier()

        # calculate divergence again
        calc_divergence.kernel.dispatch(
            thread_count=[nx, ny, nz],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            gridStart=grid_start,
            cellSize=cell_size,
            cellVelocitiesIn=velocity_advected,
            cellBlocked=blocked_buffer,
            spheres=sphere_states,
            cellDivergenceOut=cell_divergence,
            cellPressuresOut=pressure_a)
        command_encoder.global_barrier()

        # jacobi iteration for pressure again
        pressure_src, pressure_dst = pressure_a, pressure_b
        for _ in range(pressure_iterations):
            pressure_jacobi.kernel.dispatch(
                thread_count=[nx, ny, nz],
                command_encoder=command_encoder,
                containerDimensions=container_dimensions,
                cellSize=cell_size,
                cellDivergence=cell_divergence,
                cellPressuresIn=pressure_src,
                cellBlocked=blocked_buffer,
                cellPressuresOut=pressure_dst)
            command_encoder.global_barrier()
            pressure_src, pressure_dst = pressure_dst, pressure_src

        # correct velocity with pressure again
        correct_velocity.kernel.dispatch(
            thread_count=[nx, ny, nz],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            cellSize=cell_size,
            cellVelocitiesIn=velocity_advected,
            cellPressures=pressure_src,
            cellBlocked=blocked_buffer,
            numSpheres=num_spheres,
            spheres=sphere_states,
            cellVelocitiesOut=velocity_out)
        command_encoder.global_barrier()

        return pressure_src

    old_img = app.color_image
    app.color_image = app.device.create_texture(
        width=old_img.width,
        height=old_img.height,
        format=old_img.format,
        usage=(spy.TextureUsage.render_target |
               spy.TextureUsage.shader_resource |
               spy.TextureUsage.unordered_access |
               spy.TextureUsage.copy_source),
    )
    app.color_view = app.color_image.create_view()
    app.render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [spy.RenderPassColorAttachment({
            'view': app.color_view,
            'load_op': spy.LoadOp.clear,
            'store_op': spy.StoreOp.store,
            'clear_value': spy.float4(0.2, 0.2, 0.5, 1.0),
        })],
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': app.depth_view,
            'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.dont_care,
            'depth_clear_value': 1.0,
        }),
    })

    # camera for the ray marcher (same camera the raster viewer uses)
    inv_view_proj = spy.float4x4(np.linalg.inv(np.array(app.MVP.to_numpy(), dtype=np.float32).reshape(4, 4)))
    cam_pos = spy.float3(*scene.get('cam_pos', (0.0, 0.0, 0.0)))
    light_dir = np.array([0.4, 0.8, -0.6], dtype=np.float32)
    light_dir = spy.float3(*(light_dir / np.linalg.norm(light_dir)))

    def paint(command_encoder):
        paint_cols.kernel.dispatch(
            thread_count=[app.color_image.width, app.color_image.height, 1],
            command_encoder=command_encoder,
            containerDimensions=container_dimensions,
            gridStart=grid_start,
            cellSize=cell_size,
            cellColors=cell_colors_0,
            numSpheres=num_spheres,
            spheres=spheres_ss0,
            cellBlocked=cell_blocked,
            invViewProj=inv_view_proj,
            camPos=cam_pos,
            lightDir=light_dir,
            image=app.color_image)
        command_encoder.global_barrier()

    # Run after the raster pass (which clears the target) every time the frame
    # is drawn, including while the simulation is paused.
    raster_draw = app.draw
    def draw_with_fluid(command_encoder):
        raster_draw(command_encoder)
        paint(command_encoder)
    app.draw = draw_with_fluid

    def step(command_encoder):
        nonlocal spheres_ss0, spheres_ss1
        nonlocal cell_velocities_0, cell_velocities_1
        nonlocal cell_colors_0, cell_colors_1

        for _ in range(substeps):

            # get old boundaries from initial solid state
            build_bounds(command_encoder, spheres_ss0, cell_blocked_old)

            # predict initial solid state using previous solid forces
            predict_ss.kernel.dispatch(
                thread_count=[num_spheres, 1, 1],
                command_encoder=command_encoder,
                numSpheres=num_spheres,
                spheres=spheres_ss0,
                forces=total_forces,
                dt=dt,
                boundsMin=bounds_min,
                boundsMax=bounds_max,
                spheresOut=spheres_ss1)
            command_encoder.global_barrier()

            for _ in range(coupling_iterations):

                # get boundaries from predicted solid state
                build_bounds(command_encoder, spheres_ss1, cell_blocked)

                # solve temporary fluid state using initial fluid state and predicted boundaries
                temp_pressure = predict_fs(command_encoder, cell_velocities_0, velocity_temporary, cell_blocked, spheres_ss1)

                # solve solid forces from temporary fluid state
                get_forces.kernel.dispatch(
                    thread_count=[num_spheres, 1, 1],
                    command_encoder=command_encoder,
                    containerDimensions=container_dimensions,
                    gridStart=grid_start,
                    cellSize=cell_size,
                    cellVelocities=velocity_temporary,
                    cellPressures=temp_pressure,
                    numSpheres=num_spheres,
                    spheres=spheres_ss1,
                    fluidDensity=fluid_density,
                    dynamicViscosity=dynamic_viscosity,
                    dt=dt,
                    cellBlocked=cell_blocked,
                    forcesOut=fluid_forces)
                command_encoder.global_barrier()

                # combine external and fluid forces
                combine_forces.kernel.dispatch(
                    thread_count=[num_spheres, 1, 1],
                    command_encoder=command_encoder,
                    numSpheres=num_spheres,
                    externalForces=external_forces,
                    fluidForces=fluid_forces,
                    forcesOut=total_forces)
                command_encoder.global_barrier()

                # update predicted solid state from initial solid state and solid forces
                predict_ss.kernel.dispatch(
                    thread_count=[num_spheres, 1, 1],
                    command_encoder=command_encoder,
                    numSpheres=num_spheres,
                    spheres=spheres_ss0,
                    forces=total_forces,
                    dt=dt,
                    boundsMin=bounds_min,
                    boundsMax=bounds_max,
                    spheresOut=spheres_ss1)
                command_encoder.global_barrier()

            # get final boundaries from predicted solid state
            build_bounds(command_encoder, spheres_ss1, cell_blocked)

            # solve final fluid state using initial fluid state and final boundaries
            final_pressure = predict_fs(command_encoder, cell_velocities_0, cell_velocities_1, cell_blocked, spheres_ss1)

            # solve final solid forces from final fluid state
            get_forces.kernel.dispatch(
                thread_count=[num_spheres, 1, 1],
                command_encoder=command_encoder,
                containerDimensions=container_dimensions,
                gridStart=grid_start,
                cellSize=cell_size,
                cellVelocities=cell_velocities_1,
                cellPressures=final_pressure,
                numSpheres=num_spheres,
                spheres=spheres_ss1,
                fluidDensity=fluid_density,
                dynamicViscosity=dynamic_viscosity,
                dt=dt,
                cellBlocked=cell_blocked,
                forcesOut=fluid_forces)
            command_encoder.global_barrier()

            # combine external and final fluid forces for the next timestep
            combine_forces.kernel.dispatch(
                thread_count=[num_spheres, 1, 1],
                command_encoder=command_encoder,
                numSpheres=num_spheres,
                externalForces=external_forces,
                fluidForces=fluid_forces,
                forcesOut=total_forces)
            command_encoder.global_barrier()

            # calculate colors from final fluid state and old boundaries
            get_colors.kernel.dispatch(
                thread_count=[nx, ny, nz],
                command_encoder=command_encoder,
                containerDimensions=container_dimensions,
                gridStart=grid_start,
                cellSize=cell_size,
                cellVelocities=cell_velocities_1,
                cellPressures=final_pressure,
                cellColors=cell_colors_0,
                oldCellBlocked=cell_blocked_old,
                dt=dt,
                spheres=spheres_ss1,
                colorsOut=cell_colors_1)
            command_encoder.global_barrier()

            # store predicted solid state, fluid state and colors for next substep
            spheres_ss0, spheres_ss1 = spheres_ss1, spheres_ss0
            cell_velocities_0, cell_velocities_1 = cell_velocities_1, cell_velocities_0
            cell_colors_0, cell_colors_1 = cell_colors_1, cell_colors_0

    run_final(app, step, args)