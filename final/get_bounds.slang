import final_common;

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_cell_blocked(
    uint tid : SV_DispatchThreadID,
    uint numCells,
    RWStructuredBuffer<int> cellBlocked) {
    if (tid >= numCells) return;
    cellBlocked[tid] = -1;
}

[shader("compute")]
[numthreads(8, 1, 1)]
void get_bounds(uint tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    RWStructuredBuffer<int> cellBlocked) {
    if (tid >= numSpheres) { // does tid actually go up to this as expected?
        return;
    }
    Sphere sphere = spheres[tid];
    // bounding box
    float3 bbmin = sphere.center - sphere.radius;
    float3 bbmax = sphere.center + sphere.radius;
    uint rangeStartX = max(0, (int)floor((bbmin.x - gridStart.x) / cellSize.x));
    uint rangeEndX = min(containerDimensions.x - 1, (int)floor((bbmax.x - gridStart.x) / cellSize.x));
    uint rangeStartY = max(0, (int)floor((bbmin.y - gridStart.y) / cellSize.y));
    uint rangeEndY = min(containerDimensions.y - 1, (int)floor((bbmax.y - gridStart.y) / cellSize.y));
    uint rangeStartZ = max(0, (int)floor((bbmin.z - gridStart.z) / cellSize.z));
    uint rangeEndZ = min(containerDimensions.z - 1, (int)floor((bbmax.z - gridStart.z) / cellSize.z));
    for (int z = rangeStartZ; z <= rangeEndZ; z++) {
        for (int y = rangeStartY; y <= rangeEndY; y++) {
            for (int x = rangeStartX; x <= rangeEndX; x++) {
                // mark cell as blocked if sphere touches center
                uint index = x + y * containerDimensions.x + z * containerDimensions.x * containerDimensions.y;
                float3 center = gridStart + float3(x * cellSize.x, y * cellSize.y, z * cellSize.z) + 0.5 * cellSize;
                if (length(center - sphere.center) <= sphere.radius) {
                    cellBlocked[index] = tid;
                }
            }
        }
    }
}