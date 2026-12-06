import final_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void paint_cols (uint2 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    StructuredBuffer<float4> cellColors,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    StructuredBuffer<int> cellBlocked,
    RWTexture2D<float4> image) {
        uint width, height;
        image.GetDimensions(width, height);
        if (tid.x >= width || tid.y >= height) { // does tid actually go up to this as expected? does image work?
            return;
        }
    }