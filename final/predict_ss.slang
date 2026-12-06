import final_common;

[shader("compute")]
[numthreads(8, 1, 1)]
void combine_forces(
    uint tid : SV_DispatchThreadID,
    uint numSpheres,
    StructuredBuffer<float3> externalForces,
    StructuredBuffer<float3> fluidForces,
    RWStructuredBuffer<float3> forcesOut) {
    if (tid >= numSpheres) return;
    forcesOut[tid] = externalForces[tid] + fluidForces[tid];
}

[shader("compute")]
[numthreads(8, 1, 1)]
void predict_ss (uint tid : SV_DispatchThreadID,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    StructuredBuffer<float3> forces,
    float dt,
    float3 boundsMin, // container extent; the sphere is kept inside it
    float3 boundsMax,
    RWStructuredBuffer<Sphere> spheresOut) {
    if (tid >= numSpheres) {
        return;
    }
    Sphere sphere = spheres[tid];
    float3 force = forces[tid];
    float3 acceleration = force / sphere.mass;
    sphere.velocity += acceleration * dt;
    sphere.center += sphere.velocity * dt;
    // uncomment below for container wall adherence
    // // (inelastic or (super)elastic (at risk of instability)) collision with container walls
    // float3 lo = boundsMin + sphere.radius;
    // float3 hi = boundsMax - sphere.radius;
    // for (int a = 0; a < 3; a++) {
    //     if (sphere.center[a] < lo[a]) {
    //         sphere.center[a] = lo[a];
    //         // sphere.velocity[a] = max(sphere.velocity[a], 0.0); // inelastic collision
    //         sphere.velocity[a] *= -2.5; // (super)elastic collision
    //     } else if (sphere.center[a] > hi[a]) {
    //         sphere.center[a] = hi[a];
    //         // sphere.velocity[a] = min(sphere.velocity[a], 0.0); // inelastic collision
    //         sphere.velocity[a] *= -2.5; // (super)elastic collision
    //     }
    // }
    spheresOut[tid] = sphere;
}