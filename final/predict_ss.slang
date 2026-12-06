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
    RWStructuredBuffer<Sphere> spheresOut) {
    if (tid >= numSpheres) { // does tid actually go up to this as expected?
        return;
    }
    Sphere sphere = spheres[tid];
    float3 force = forces[tid];
    float3 acceleration = force / sphere.mass;
    sphere.velocity += acceleration * dt;
    sphere.center += sphere.velocity * dt;
    spheresOut[tid] = sphere;
}