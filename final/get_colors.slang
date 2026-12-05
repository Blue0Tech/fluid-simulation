[shader("compute")]
[numthreads(8, 8, 8)]
void get_colors (uint tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    StructuredBuffer<float3> cellVelocities,
    StructuredBuffer<float> cellPressures,
    StructuredBuffer<float4> cellColors, // may not be needed
    uint numSpheres,
    StructuredBuffer<Sphere> spheres, // no type for spheres yet
    RWStructuredBuffer<float4> colorsOut) {
        if (tid >= containerDimensions.x * containerDimensions.y * containerDimensions.z) { // does tid actually go up to this as expected?
            return;
        }
    }