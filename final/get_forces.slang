// trilinear interpolation of fluid velocity, exclude solid cells
bool samFluVel(float3 p, uint3 dims, float3 gridStart, float3 h, StructuredBuffer<float3> vels,
    StructuredBuffer<bool> blocked, out float3 result) {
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
        if (blocked[idx])
            continue;
        float3 w = float3(
            x == 0 ? 1-f.x : f.x,
            y == 0 ? 1-f.y : f.y,
            z == 0 ? 1-f.z : f.z
        );
        float weight = w.x * w.y * w.z;
        result += vels[idx] * weight;
        weightSum += weight;
    }
    if (weightSum < 1e-6)
        return false;
    result /= weightSum;
    return true;
}

// fill in missing velocities inside sphere by projecting itself outside, relative to surface
bool samSphVel(float3 p, Sphere sphere, uint3 dims,
    float3 gridStart, float3 h, StructuredBuffer<float3> vels,
    StructuredBuffer<uint> blocked, out float3 result)
{
    float3 r = p - sphere.center;
    float d = length(r);

    if (d < sphere.radius)
    {
        if (d < 1e-6)
            return false;

        float3 n = r / d;

        float3 reflected = p - 2.0 * (d - sphere.radius) * n;

        float3 fluidVelocity;

        if (!samFluVel(reflected, dims, gridStart, h,
            vels, blocked, fluidVelocity))
            return false;

        result = 2.0 * sphere.velocity - fluidVelocity;
        return true;
    }

    return samFluVel(p, dims, gridStart, h,
        vels, blocked, result);
}

// estimate fluid velocity Jacobian with central differences
bool samVelJ(float3 p, Sphere sphere, uint3 dims,
    float3 gridStart, float3 h, StructuredBuffer<float3> vels,
    StructuredBuffer<uint> blocked, out float3x3 J)
{
    float3 xp, xm, yp, ym, zp, zm;

    if (!samWallVel(p + float3(h.x,0,0), sphere, dims,
        gridStart, h, vels, blocked, xp)) return false;
    if (!samWallVel(p - float3(h.x,0,0), sphere, dims,
        gridStart, h, vels, blocked, xm)) return false;
    if (!samWallVel(p + float3(0,h.y,0), sphere, dims,
        gridStart, h, vels, blocked, yp)) return false;
    if (!samWallVel(p - float3(0,h.y,0), sphere, dims,
        gridStart, h, vels, blocked, ym)) return false;
    if (!samWallVel(p + float3(0,0,h.z), sphere, dims,
        gridStart, h, vels, blocked, zp)) return false;
    if (!samWallVel(p - float3(0,0,h.z), sphere, dims,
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
    StructuredBuffer<Sphere> spheres, // no type for spheres yet
    float fluidDensity, // given constant
    float dynamicViscosity, // given constant,
    StructuredBuffer<bool> cellBlocked,
    RWStructuredBuffer<float3> forcesOut) {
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
    float3 totalForce = float3(0.0, 0.0, 0.0);
    for (int z = rangeStartZ; z <= rangeEndZ; z++) {
        for (int y = rangeStartY; y <= rangeEndY; y++) {
            for (int x = rangeStartX; x <= rangeEndX; x++) {
                // only work with cells at surface of sphere
                uint cellIndex = x + y * containerDimensions.x + z * containerDimensions.x * containerDimensions.y;
                float3 cellCenter = gridStart + float3(x + 0.5, y + 0.5, z + 0.5) * cellSize;
                float3 r = sphere.center - cellCenter;
                float distance = length(r);
                if (distance < 1e-6) continue;
                float3 normal = r / distance;
                float signedDistance = distance - sphere.radius;
                float projectedWidth = dot(abs(normal), cellSize);
                float halfProjectedWidth = projectedWidth / 2;
                if (abs(signedDistance) > halfProjectedWidth) continue;
                float3 surfacePosition = sphere.center + sphere.radius * normal;
                if (signedDistance < 0) continue;
                if (cellBlocked[cellIndex]) continue;
                // find force due to pressure and viscosity
                float cellVolume = cellSize.x * cellSize.y * cellSize.z;
                float area = cellVolume / projectedWidth;
                float pressure = cellPressures[cellIndex];
                float3 fluidVelocity = cellVelocities[cellIndex];
                float3 pressureForce = -pressure * area * normal;
                float3x3 velJ = samVelJ(surfacePosition, sphere.velocity);
                float3 viscousForce = dynamicViscosity * area * mul(velJ + transpose(velJ), normal);
                totalForce += pressureForce + viscousForce;
            }
        }
    }
    forcesOut[tid] = totalForce;
}