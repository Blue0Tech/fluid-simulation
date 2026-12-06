// trilinear interpolation of fluid color, exclude solid cells
bool samFluCol(float3 p, uint3 dims, float3 gridStart, float3 h, StructuredBuffer<float4> cols,
    StructuredBuffer<int> blocked, out float4 result) {
    float3 q = (p - gridStart) / h - 0.5;
    int3 base = (int3)floor(q);
    float3 f = q - float3(base);
    result = 0;
    float weightSum = 0;
    for (int z = 0; z <= 1; z++)
    for (int y = 0; y <= 1; y++)
    for (int x = 0; x <= 1; x++)
    {
        int3 c = base + int3(x, y, z);
        if (any(c < 0) || any(c >= int3(dims)))
            continue;
        uint idx = c.x + dims.x * (c.y + dims.y * c.z);
        if (blocked[idx] >= 0)
            continue;
        float3 w = float3(
            x == 0 ? 1-f.x : f.x,
            y == 0 ? 1-f.y : f.y,
            z == 0 ? 1-f.z : f.z
        );
        float weight = w.x * w.y * w.z;
        result += cols[idx] * weight;
        weightSum += weight;
    }
    if (weightSum < 1e-6)
        return false;
    result /= weightSum;
    return true;
}

[shader("compute")]
[numthreads(8, 8, 8)]
void get_colors (uint3 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    StructuredBuffer<float3> cellVelocities,
    StructuredBuffer<float> cellPressures,
    StructuredBuffer<float4> cellColors,
    StructuredBuffer<int> oldCellBlocked,
    RWStructuredBuffer<float4> colorsOut) {
        if (tid.x >= containerDimensions.x || tid.y >= containerDimensions.y || tid.z >= containerDimensions.z) { // does tid actually go up to this as expected?
            return;
        }
        uint index = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
        float3 cellCenter = gridStart + float3(tid.x * cellSize.x, tid.y * cellSize.y, tid.z * cellSize.z) + 0.5 * cellSize;
        float4 color;
        // get color using backwarping method
        if (samFluCol(cellCenter, containerDimensions, gridStart, cellSize, cellColors, oldCellBlocked, color)) {
            colorsOut[index] = color;
        } else colorsOut[index] = cellColors[index]; // no change
    }