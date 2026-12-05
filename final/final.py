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

def hw4_5(args):
    # 4.5: collision with static geometry

    scene = load_scene(args)
    app = final_app.FinalApp(scene)
    num_particles = app.num_particles
    substeps = scene.get('substeps', 4)
    iterations = scene.get('iterations', 10)
    dt = FRAME_DT / substeps

    row_ptr, neighbors, neighbor_rest = build_csr(
        num_particles, scene['constraint_edges'], scene['rest_lengths'])

    old_positions = buffer.structured_typed_buffer_from_numpy(
        app.device, scene['positions'].copy(), 'float3')
    scratch_positions = buffer.structured_typed_buffer_from_numpy(
        app.device, scene['positions'].copy(), 'float3')
    row_ptr_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, row_ptr, 'uint')
    neighbor_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, neighbors, 'uint')
    neighbor_rest_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, neighbor_rest, 'float')
    # One contact per particle
    contact_planes = buffer.structured_typed_buffer_from_numpy(
        app.device, np.zeros((num_particles, 4), dtype=np.float32), 'float4')

    collision_distance = float(scene['collision_distance'])
    contact_margin = float(scene['contact_margin'])

    predict = device.load_compute_shader(
        app.device, 'hw4/hw4_2.slang', 'predict')
    detect = device.load_compute_shader(
        app.device, 'hw4/hw4_5.slang', 'detect_collision')
    project = device.load_compute_shader(
        app.device, 'hw4/hw4_5.slang', 'project_constraints')
    update = device.load_compute_shader(
        app.device, 'hw4/hw4_5.slang', 'update_velocity')

    def step(command_encoder):
        nonlocal scratch_positions
        for _ in range(substeps):
            # Predict position
            predict.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=app.positions, old_positions=old_positions,
                velocities=app.velocities, inv_masses=app.inv_masses,
                num_particles=num_particles, dt=dt)
            command_encoder.global_barrier()

            # Generate contact
            detect.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=app.positions, inv_masses=app.inv_masses,
                planes=app.planes, spheres=app.spheres,
                contact_planes=contact_planes,
                num_particles=num_particles,
                num_planes=app.num_planes,
                num_spheres=app.num_spheres,
                collision_distance=collision_distance,
                contact_margin=contact_margin)
            command_encoder.global_barrier()

            # Project constraints using Jacobi iteration
            src, dst = app.positions, scratch_positions
            for _ in range(iterations):
                project.kernel.dispatch(
                    thread_count=[num_particles, 1, 1],
                    command_encoder=command_encoder,
                    positions_in=src, positions_out=dst,
                    old_positions=old_positions,
                    inv_masses=app.inv_masses,
                    row_ptr=row_ptr_buffer, neighbors=neighbor_buffer,
                    neighbor_rest=neighbor_rest_buffer,
                    contact_planes=contact_planes,
                    num_particles=num_particles,
                    static_friction=scene['static_friction'],
                    kinetic_friction=scene['kinetic_friction'])
                command_encoder.global_barrier()
                src, dst = dst, src
            app.positions, scratch_positions = src, dst

            # Update velocity
            update.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=app.positions, old_positions=old_positions,
                velocities=app.velocities, inv_masses=app.inv_masses,
                num_particles=num_particles, dt=dt)
            command_encoder.global_barrier()

    run_final(app, step, args)

def hw4_6(args):
    # 4.6: static triangle mesh collision with stackless BVH

    scene = load_scene(args)
    app = final_app.FinalApp(scene)

    predict = device.load_compute_shader(app.device, 'hw4/hw4_2.slang', 'predict')
    detect = device.load_compute_shader(
        app.device, 'hw4/hw4_6.slang', 'detect_collision')
    project = device.load_compute_shader(
        app.device, 'hw4/hw4_5.slang', 'project_constraints')
    update = device.load_compute_shader(
        app.device, 'hw4/hw4_5.slang', 'update_velocity')

    num_particles = app.num_particles
    substeps = scene.get('substeps', 4)
    iterations = scene.get('iterations', 10)
    dt = FRAME_DT / substeps

    row_ptr, neighbors, neighbor_rest = build_csr(
        num_particles, scene['constraint_edges'], scene['rest_lengths'])

    old_positions = buffer.structured_typed_buffer_from_numpy(
        app.device, scene['positions'].copy(), 'float3')
    scratch_positions = buffer.structured_typed_buffer_from_numpy(
        app.device, scene['positions'].copy(), 'float3')
    row_ptr_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, row_ptr, 'uint')
    neighbor_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, neighbors, 'uint')
    neighbor_rest_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, neighbor_rest, 'float')
    # One contact per particle
    contact_planes = buffer.structured_typed_buffer_from_numpy(
        app.device, np.zeros((num_particles, 4), dtype=np.float32), 'float4')

    collision_distance = float(scene['collision_distance'])
    contact_margin = float(scene['contact_margin'])

    # Collision mesh buffers & BVH building
    mesh = scene['collision_mesh']
    mesh_vertices = np.ascontiguousarray(mesh['vertices'], dtype=np.float32)
    mesh_vertex_normals = np.ascontiguousarray(mesh['vertex_normals'], dtype=np.float32)
    mesh_triangles = np.ascontiguousarray(mesh['triangles'], dtype=np.uint32)
    bvh_nodes = []
    mesh_triangles = bvh.build_bvh(mesh_vertices, mesh_triangles, bvh_nodes)
    mesh_vertices_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, mesh_vertices, 'float3')
    mesh_vertex_normals_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, mesh_vertex_normals, 'float3')
    mesh_triangles_buffer = buffer.structured_typed_buffer_from_numpy(
        app.device, mesh_triangles, 'uint3')
    bvh_nodes_buffer = buffer.create_structured_buffer(
        app.device, detect.module.BVHNode, bvh_nodes)

    # One contact per particle
    contact_planes = buffer.structured_typed_buffer_from_numpy(
        app.device, np.zeros((num_particles, 4), dtype=np.float32), 'float4')

    collision_distance = float(scene['collision_distance'])
    contact_margin = float(scene['contact_margin'])

    def step(command_encoder):
        nonlocal scratch_positions
        for _ in range(substeps):
            # Predict position
            predict.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=app.positions, old_positions=old_positions,
                velocities=app.velocities, inv_masses=app.inv_masses,
                num_particles=num_particles, dt=dt)
            command_encoder.global_barrier()

            # Generate contact
            detect.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=app.positions, inv_masses=app.inv_masses,
                planes=app.planes, spheres=app.spheres,
                mesh_vertices=mesh_vertices_buffer,
                mesh_triangles=mesh_triangles_buffer,
                mesh_vertex_normals=mesh_vertex_normals_buffer,
                bvh_nodes=bvh_nodes_buffer,
                contact_planes=contact_planes,
                num_particles=num_particles,
                num_planes=app.num_planes,
                num_spheres=app.num_spheres,
                num_bvh_nodes=len(bvh_nodes),
                collision_distance=collision_distance,
                contact_margin=contact_margin)
            command_encoder.global_barrier()

            # Project the constraints
            src, dst = app.positions, scratch_positions
            for _ in range(iterations):
                project.kernel.dispatch(
                    thread_count=[num_particles, 1, 1],
                    command_encoder=command_encoder,
                    positions_in=src, positions_out=dst,
                    old_positions=old_positions,
                    inv_masses=app.inv_masses,
                    row_ptr=row_ptr_buffer, neighbors=neighbor_buffer,
                    neighbor_rest=neighbor_rest_buffer,
                    contact_planes=contact_planes,
                    num_particles=num_particles,
                    static_friction=scene['static_friction'],
                    kinetic_friction=scene['kinetic_friction'])
                command_encoder.global_barrier()
                src, dst = dst, src
            app.positions, scratch_positions = src, dst

            # Reconstruct velocities
            update.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=app.positions, old_positions=old_positions,
                velocities=app.velocities, inv_masses=app.inv_masses,
                num_particles=num_particles, dt=dt)
            command_encoder.global_barrier()

    run_final(app, step, args)

def render_final(args):

    scene = load_scene(args)
    app = final_app.FinalApp(scene)
    predict_ss = device.load_compute_shader(app.device, 'final/predict_ss.slang', 'predict_ss')
    # get_bounds = device.load_compute_shader(app.device, 'final/get_bounds.slang', 'get_bounds') (may not be needed)
    predict_fs = device.load_compute_shader(app.device, 'final/predict_fs.slang', 'predict_fs')
    get_forces = device.load_compute_shader(app.device, 'final/get_forces.slang', 'get_forces')
    get_colors = device.load_compute_shader(app.device, 'final/get_colors.slang', 'get_colors')
    paint_cols = device.load_compute_shader(app.device, 'final/paint_cols.slang', 'paint_cols')
    numItrs = 3
    # between iterations, store solid state, fluid state and solid forces (colors may not be needed)
    def step(command_encoder):
        # predict solid state (ss1) from initial solid state (ss0) and solid forces (weight or propulsion from arrow keys, and initial solid forces)
        for _ in range(numItrs):
            # get boundaries from predicted solid state (ss1)
            # solve for (temporary) fluid state using initial fluid state (fs0) and boundaries
            # solve for solid forces using temporary fluid state and boundaries
            # update predicted solid state (ss1) with prediction from initial solid state (ss0) and solid forces
        #  get boundaries from predicted solid state (ss1) (may not be necessary directly, can get it from sphere data)
        # solve for predicted fluid state (fs1) using initial fluid state (fs0) and boundaries
        # solve for solid forces from predicted fluid state (fs1) and boundaries
        # solve for colors from predicted fluid state (fs1) and boundaries
        # shade colors from fluids and solids (previous colors may not be needed)
    run_final(app, step, args)
