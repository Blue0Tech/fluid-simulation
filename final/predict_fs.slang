[shader("compute")]
[numthreads(8, 8, 8)]
void predict_fs (uint tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    StructuredBuffer<float3> cellVelocities,
    StructuredBuffer<float> cellPressures,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres, // no type for spheres yet
    float fluidDensity, // given constant
    float dynamicViscosity, // given constant
    float dt,
    RWStructuredBuffer<float3> forcesOut) {
        if (tid >= numSpheres) { // does tid actually go up to this as expected?
            return;
        }
    }