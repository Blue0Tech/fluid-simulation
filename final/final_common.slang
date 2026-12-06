import "slangpy";

typedef struct {
    float3 center;
    float radius;
    float3 velocity;
    float mass;
    float4 color;
} Sphere;

// trilinear interpolation of fluid velocity, exclude solid cells
bool samFluVel(float3 p, uint3 dims, float3 gridStart, float3 h, StructuredBuffer<float3> vels,
    StructuredBuffer<int> blocked, out float3 result) {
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
    StructuredBuffer<int> blocked, out float3 result)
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