[shader("compute")]
[numthreads(8, 8, 8)]
void predict_ss (uint tid : SV_DispatchThreadID,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres, // no type for spheres yet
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