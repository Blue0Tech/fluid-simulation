import final_common;

// estimate fluid velocity Jacobian with central differences
bool samVelJ(float3 p, Sphere sphere, uint3 dims,
    float3 gridStart, float3 h, StructuredBuffer<float3> vels,
    StructuredBuffer<int> blocked, out float3x3 J)
{
    float3 xp, xm, yp, ym, zp, zm;

    if (!samSphVel(p + float3(h.x,0,0), sphere, dims,
        gridStart, h, vels, blocked, xp)) return false;
    if (!samSphVel(p - float3(h.x,0,0), sphere, dims,
        gridStart, h, vels, blocked, xm)) return false;
    if (!samSphVel(p + float3(0,h.y,0), sphere, dims,
        gridStart, h, vels, blocked, yp)) return false;
    if (!samSphVel(p - float3(0,h.y,0), sphere, dims,
        gridStart, h, vels, blocked, ym)) return false;
    if (!samSphVel(p + float3(0,0,h.z), sphere, dims,
        gridStart, h, vels, blocked, zp)) return false;
    if (!samSphVel(p - float3(0,0,h.z), sphere, dims,
        gridStart, h, vels, blocked, zm)) return false;

    float3 dUdx = (xp - xm) / (2*h.x);
    float3 dUdy = (yp - ym) / (2*h.y);
    float3 dUdz = (zp - zm) / (2*h.z);

    J = float3x3(
        dUdx.x, dUdy.x, dUdz.x,
        dUdx.y, dUdy.y, dUdz.y,
        dUdx.z, dUdy.z, dUdz.z
    );

    return true;
}

[shader("compute")]
[numthreads(8, 1, 1)]
void get_forces (uint tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart, // start position within scene
    float3 cellSize,
    StructuredBuffer<float3> cellVelocities,
    StructuredBuffer<float> cellPressures,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    float fluidDensity, // given constant
    float dynamicViscosity, // given constant,
    float dt,
    StructuredBuffer<int> cellBlocked,
    RWStructuredBuffer<float3> forcesOut) {
    if (tid >= numSpheres) { //  actually go up to this as expected?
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
    float3 totalForce = float3(0.0, 0.0, 0.0);
    for (int z = rangeStartZ; z <= rangeEndZ; z++) {
        for (int y = rangeStartY; y <= rangeEndY; y++) {
            for (int x = rangeStartX; x <= rangeEndX; x++) {
                // only work with cells at surface of sphere
                uint cellIndex = x + y * containerDimensions.x + z * containerDimensions.x * containerDimensions.y;
                float3 cellCenter = gridStart + float3(x + 0.5, y + 0.5, z + 0.5) * cellSize;
                float3 r = cellCenter - sphere.center;
                float distance = length(r);
                if (distance < 1e-6) continue;
                float3 normal = r / distance;
                float signedDistance = distance - sphere.radius;
                float projectedWidth = dot(abs(normal), cellSize);
                float halfProjectedWidth = projectedWidth / 2;
                if (abs(signedDistance) > halfProjectedWidth) continue;
                float3 surfacePosition = sphere.center + sphere.radius * normal;
                if (signedDistance < 0) continue;
                if (cellBlocked[cellIndex] >= 0) continue;
                // find force due to pressure and viscosity
                float cellVolume = cellSize.x * cellSize.y * cellSize.z;
                float area = cellVolume / projectedWidth;
                float pressure = fluidDensity * cellPressures[cellIndex] / dt;
                float3 pressureForce = -pressure * area * normal;
                totalForce += pressureForce;
                float3x3 velJ;
                if(!samVelJ(surfacePosition, sphere, containerDimensions, gridStart, cellSize, cellVelocities, cellBlocked, velJ)) continue;
                float3 viscousForce = dynamicViscosity * area * mul(velJ + transpose(velJ), normal);
                totalForce += viscousForce;
            }
        }
    }
    forcesOut[tid] = totalForce;
}