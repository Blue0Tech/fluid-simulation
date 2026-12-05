[shader("compute")]
[numthreads(8, 8, 1)]
void paint_cols (uint tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    StructuredBuffer<float4> cellColors,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres, // no type for spheres yet
    StructuredBuffer<bool> cellBlocked,
    RWTexture2D<float4> image) {
        if (tid.x >= image.width || tid.y >= image.height) { // does tid actually go up to this as expected? does image work?
            return;
        }
    }