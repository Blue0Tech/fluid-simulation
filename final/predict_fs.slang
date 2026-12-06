import final_common;

[shader("compute")]
[numthreads(8, 8, 8)]
void apply_forces(
    uint3 tid : SV_DispatchThreadID,
    uniform uint3 containerDimensions,
    StructuredBuffer<float3> cellVels,
    StructuredBuffer<int> cellBlocked,
    uniform uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    float dt,
    RWStructuredBuffer<float3> cellVelsOut) {
    if (any(tid >= containerDimensions)) return;
    float3 velocity = float3(0.0, 0.0, 0.0);
    uint cellIndex = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
    if (cellBlocked[cellIndex] == -1) {
        // velocity.y = -9.81 * dt; // gravity applies
        velocity.y = 0.0; // intentional - treat fluid as if in vacuum
    } else {
        velocity = spheres[cellBlocked[cellIndex]].velocity;
    }
    cellVelsOut[cellIndex] = cellVels[cellIndex] + velocity;
}

float3 get_diffusion_neighbor(
    int3 neighborCoord,
    uint3 containerDimensions,
    float3 gridStart,
    float3 cellSize,
    float3 centerVelocityIter,
    StructuredBuffer<float3> cellVelocitiesIter,
    StructuredBuffer<int> cellBlocked,
    StructuredBuffer<Sphere> spheres) {
    int3 dims = int3(containerDimensions);
    // outside container: stationary, free-slip wall
    if (any(neighborCoord < 0) || any(neighborCoord >= dims)) {
        float3 ghostVelocity = centerVelocityIter;
        if (neighborCoord.x < 0 || neighborCoord.x >= dims.x)
            ghostVelocity.x = -ghostVelocity.x;
        else if (neighborCoord.y < 0 || neighborCoord.y >= dims.y)
            ghostVelocity.y = -ghostVelocity.y;
        else
            ghostVelocity.z = -ghostVelocity.z;
        return ghostVelocity;
    }
    // // outside container: stationary, no-slip wall
    // if (any(neighborCoord < 0) || any(neighborCoord >= dims)) {
    //     return -centerVelocityIter;
    // }
    int neighborIndex = neighborCoord.x + neighborCoord.y * dims.x + neighborCoord.z * dims.x * dims.y;
    int sphereId = cellBlocked[neighborIndex];
    if (sphereId == -1) return cellVelocitiesIter[neighborIndex];
    Sphere sphere = spheres[sphereId];
    float3 neighborPosition = gridStart + (float3(neighborCoord) + 0.5) * cellSize;
    float3 boundaryVelocity;
    if (samSphVel(neighborPosition, sphere, containerDimensions, gridStart, cellSize, cellVelocitiesIter, cellBlocked, boundaryVelocity))
        return boundaryVelocity;
    // reflected ghost
    return 2.0 * sphere.velocity - centerVelocityIter;
}

[shader("compute")]
[numthreads(8, 8, 8)]
void diffuse_velocity(
    uint3 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart,
    float3 cellSize,
    StructuredBuffer<float3> cellVelocitiesBase,
    StructuredBuffer<float3> cellVelocitiesIter,
    StructuredBuffer<int> cellBlocked,
    StructuredBuffer<Sphere> spheres,
    float fluidDensity,
    float dynamicViscosity,
    float dt,
    RWStructuredBuffer<float3> cellVelocitiesOut) {
    if (any(tid >= containerDimensions)) return;
    uint index = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
    int sphereId = cellBlocked[index];
    // solid cell maintains velocity of solid
    if (sphereId >= 0) {
        cellVelocitiesOut[index] = spheres[sphereId].velocity;
        return;
    }
    // kinematic viscosity
    float nu = dynamicViscosity / max(fluidDensity, 1e-8);
    // diffusion coefficients
    float ax = nu * dt / max(cellSize.x * cellSize.x, 1e-12);
    float ay = nu * dt / max(cellSize.y * cellSize.y, 1e-12);
    float az = nu * dt / max(cellSize.z * cellSize.z, 1e-12);
    float denominator = 1.0 + 2.0 * (ax + ay + az);
    float3 centerVelocity = cellVelocitiesIter[index];
    int3 c = int3(tid);
    // get all six neighbouring velocities
    float3 left = get_diffusion_neighbor(c + int3(-1, 0, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIter, cellBlocked, spheres);
    float3 right = get_diffusion_neighbor(c + int3(1, 0, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIter, cellBlocked, spheres);
    float3 bottom = get_diffusion_neighbor(c + int3(0, -1, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIter, cellBlocked, spheres);
    float3 top = get_diffusion_neighbor(c + int3(0, 1, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIter, cellBlocked, spheres);
    float3 back = get_diffusion_neighbor(c + int3(0, 0, -1), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIter, cellBlocked, spheres);
    float3 front = get_diffusion_neighbor(c + int3(0, 0, 1), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIter, cellBlocked, spheres);
    // Jacobi diffusion update
    float3 velocity = cellVelocitiesBase[index] + ax * (left + right) + ay * (bottom + top) + az * (back + front);
    cellVelocitiesOut[index] = velocity / denominator;
}

[shader("compute")]
[numthreads(8, 8, 8)]
void calc_divergence(
    uint3 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart,
    float3 cellSize,
    StructuredBuffer<float3> cellVelocitiesIn,
    StructuredBuffer<int> cellBlocked,
    StructuredBuffer<Sphere> spheres,
    RWStructuredBuffer<float> cellDivergenceOut,
    RWStructuredBuffer<float> cellPressuresOut) {
    if (any(tid >= containerDimensions)) return;
    uint index = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
    int sphereId = cellBlocked[index];
    // solid cells have no fluid divergence
    if (sphereId >= 0) {
        cellDivergenceOut[index] = 0.0;
        cellPressuresOut[index] = 0.0;
        return;
    }
    float3 centerVelocity = cellVelocitiesIn[index];
    int3 c = int3(tid);
    // get all six neighbouring velocities
    float3 left = get_diffusion_neighbor(c + int3(-1, 0, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIn, cellBlocked, spheres);
    float3 right = get_diffusion_neighbor(c + int3(1, 0, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIn, cellBlocked, spheres);
    float3 bottom = get_diffusion_neighbor(c + int3(0, -1, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIn, cellBlocked, spheres);
    float3 top = get_diffusion_neighbor(c + int3(0, 1, 0), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIn, cellBlocked, spheres);
    float3 back = get_diffusion_neighbor(c + int3(0, 0, -1), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIn, cellBlocked, spheres);
    float3 front = get_diffusion_neighbor(c + int3(0, 0, 1), containerDimensions, gridStart, cellSize, centerVelocity, cellVelocitiesIn, cellBlocked, spheres);
    // calculate divergence using central difference
    float divergence = 0.5 * ((right.x - left.x) / cellSize.x + (top.y - bottom.y) / cellSize.y + (front.z - back.z) / cellSize.z);
    cellDivergenceOut[index] = divergence;
    // initialise pressure for the upcoming jacobi iterations
    cellPressuresOut[index] = 0.0;
}

float get_pressure_neighbor(
    int3 neighborCoord,
    int3 dims,
    float centerPressure,
    StructuredBuffer<float> cellPressures,
    StructuredBuffer<int> cellBlocked,
    out bool isFluid) {
    // outside container: zero normal pressure gradient
    if (any(neighborCoord < 0) || any(neighborCoord >= dims)) {
        isFluid = false;
        return centerPressure;
    }
    int neighborIndex = neighborCoord.x + neighborCoord.y * dims.x + neighborCoord.z * dims.x * dims.y;
    isFluid = cellBlocked[neighborIndex] == -1;
    // solid neighbour: zero normal pressure gradient
    return isFluid ? cellPressures[neighborIndex] : centerPressure;
}

[shader("compute")]
[numthreads(8, 8, 8)]
void pressure_jacobi(
    uint3 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 cellSize,
    StructuredBuffer<float> cellDivergence,
    StructuredBuffer<float> cellPressuresIn,
    StructuredBuffer<int> cellBlocked,
    RWStructuredBuffer<float> cellPressuresOut) {
    if (any(tid >= containerDimensions)) return;
    uint index = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
    // solid cells have no fluid pressure
    if (cellBlocked[index] >= 0) {
        cellPressuresOut[index] = 0.0;
        return;
    }
    int3 c = int3(tid);
    int3 dims = int3(containerDimensions);
    // pressure coefficients
    float ax = 1.0 / (cellSize.x * cellSize.x);
    float ay = 1.0 / (cellSize.y * cellSize.y);
    float az = 1.0 / (cellSize.z * cellSize.z);
    float centerPressure = cellPressuresIn[index];
    float pressureSum = 0.0;
    float denominator = 0.0;
    bool isFluid;
    // get six neighbouring pressures
    float pLeft = get_pressure_neighbor(c + int3(-1, 0, 0), dims, centerPressure, cellPressuresIn, cellBlocked, isFluid);
    if (isFluid) { pressureSum += ax * pLeft; denominator += ax; }
    float pRight = get_pressure_neighbor(c + int3(1, 0, 0), dims, centerPressure, cellPressuresIn, cellBlocked, isFluid);
    if (isFluid) { pressureSum += ax * pRight; denominator += ax; }
    float pBottom = get_pressure_neighbor(c + int3(0, -1, 0), dims, centerPressure, cellPressuresIn, cellBlocked, isFluid);
    if (isFluid) { pressureSum += ay * pBottom; denominator += ay; }
    float pTop = get_pressure_neighbor(c + int3(0, 1, 0), dims, centerPressure, cellPressuresIn, cellBlocked, isFluid);
    if (isFluid) { pressureSum += ay * pTop; denominator += ay; }
    float pBack = get_pressure_neighbor(c + int3(0, 0, -1), dims, centerPressure, cellPressuresIn, cellBlocked, isFluid);
    if (isFluid) { pressureSum += az * pBack; denominator += az; }
    float pFront = get_pressure_neighbor(c + int3(0, 0, 1), dims, centerPressure, cellPressuresIn, cellBlocked, isFluid);
    if (isFluid) { pressureSum += az * pFront; denominator += az; }
    // handle isolated fluid cells
    if (denominator == 0.0) {
        cellPressuresOut[index] = 0.0;
        return;
    }
    // Jacobi pressure update
    cellPressuresOut[index] = (pressureSum - cellDivergence[index]) / denominator;
}

float pressure_gradient_component(float pMinus, bool hasMinus, float pPlus, bool hasPlus, float pCenter, float h) {
    if (!hasMinus) pMinus = pCenter;
    if (!hasPlus) pPlus = pCenter;
    return (pPlus - pMinus) / (2.0 * h);
}

[shader("compute")]
[numthreads(8, 8, 8)]
void correct_velocity(
    uint3 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 cellSize,
    StructuredBuffer<float3> cellVelocitiesIn,
    StructuredBuffer<float> cellPressures,
    StructuredBuffer<int> cellBlocked,
    uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    RWStructuredBuffer<float3> cellVelocitiesOut) {
    if (any(tid >= containerDimensions)) return;
    uint index = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
    int sphereId = cellBlocked[index];
    // solid cell maintains velocity of solid
    if (sphereId >= 0) {
        cellVelocitiesOut[index] = spheres[sphereId].velocity;
        return;
    }
    int3 c = int3(tid);
    int3 dims = int3(containerDimensions);
    float centerPressure = cellPressures[index];
    // get six neighbouring pressures
    bool hasLeft, hasRight;
    bool hasBottom, hasTop;
    bool hasBack, hasFront;
    float pLeft = get_pressure_neighbor(c + int3(-1, 0, 0), dims, centerPressure, cellPressures, cellBlocked, hasLeft);
    float pRight = get_pressure_neighbor(c + int3(1, 0, 0), dims, centerPressure, cellPressures, cellBlocked, hasRight);
    float pBottom = get_pressure_neighbor(c + int3(0, -1, 0), dims, centerPressure, cellPressures, cellBlocked, hasBottom);
    float pTop = get_pressure_neighbor(c + int3(0, 1, 0), dims, centerPressure, cellPressures, cellBlocked, hasTop);
    float pBack = get_pressure_neighbor(c + int3(0, 0, -1), dims, centerPressure, cellPressures, cellBlocked, hasBack);
    float pFront = get_pressure_neighbor(c + int3(0, 0, 1), dims, centerPressure, cellPressures, cellBlocked, hasFront);
    // calculate central pressure gradient
    float3 pressureGradient = float3(pressure_gradient_component(pLeft, hasLeft, pRight, hasRight, centerPressure, cellSize.x),
        pressure_gradient_component(pBottom, hasBottom, pTop, hasTop, centerPressure, cellSize.y),
        pressure_gradient_component(pBack, hasBack, pFront, hasFront, centerPressure, cellSize.z));
    // subtract pressure gradient from velocity
    cellVelocitiesOut[index] = cellVelocitiesIn[index] - pressureGradient;
}

// sample velocity, delegate to appropriate sampler
bool samVel(
    float3 p,
    uint3 dims,
    float3 gridStart,
    float3 h,
    StructuredBuffer<float3> vels,
    StructuredBuffer<int> blocked,
    StructuredBuffer<Sphere> spheres,
    out float3 result) {
    int3 c = (int3)floor((p - gridStart) / h);
    if (any(c < 0) || any(c >= int3(dims))) return false;
    int idx = c.x + c.y * dims.x + c.z * dims.x * dims.y;
    int sphereId = blocked[idx];
    // position belongs to solid
    if (sphereId >= 0)
        return samSphVel(p, spheres[sphereId], dims, gridStart, h, vels, blocked, result);
    // position belongs to fluid
    return samFluVel(p, dims, gridStart, h, vels, blocked, result);
}

float3 reflect_backtrace(
    float3 p,
    float3 minPosition,
    float3 maxPosition,
    out float3 reflectionSign) {
    float3 span = max(
        maxPosition - minPosition,
        float3(1e-6, 1e-6, 1e-6)
    );
    // position relative to lower boundary
    float3 q = (p - minPosition) / span;
    float3 tile = floor(q);
    float3 f = q - tile;
    float3 odd = tile - 2.0 * floor(tile * 0.5);
    // revert flips
    float3 folded = lerp(f, 1.0 - f, odd);
    reflectionSign = 1.0 - 2.0 * odd;
    return minPosition + folded * span;
}

[shader("compute")]
[numthreads(8, 8, 8)]
void advect_velocity(
    uint3 tid : SV_DispatchThreadID,
    uint3 containerDimensions,
    float3 gridStart,
    float3 cellSize,
    StructuredBuffer<float3> cellVelocitiesIn,
    StructuredBuffer<int> cellBlocked,
    StructuredBuffer<Sphere> spheres,
    float dt,
    RWStructuredBuffer<float3> cellVelocitiesOut) {
    if (any(tid >= containerDimensions)) return;
    uint index = tid.x + tid.y * containerDimensions.x + tid.z * containerDimensions.x * containerDimensions.y;
    int sphereId = cellBlocked[index];
    if (sphereId >= 0) {
        cellVelocitiesOut[index] = spheres[sphereId].velocity;
        return;
    }
    float3 position = gridStart + (float3(tid) + 0.5) * cellSize;
    float3 velocity = cellVelocitiesIn[index];
    float3 backPosition = position - velocity * dt;
    float3 minPosition = gridStart;
    float3 maxPosition = gridStart + float3(containerDimensions) * cellSize;
    float3 reflectionSign;
    backPosition = reflect_backtrace(backPosition, minPosition, maxPosition, reflectionSign);
    float3 advectedVelocity;
    if (samVel(backPosition, containerDimensions, gridStart, cellSize, cellVelocitiesIn, cellBlocked, spheres, advectedVelocity)){
        advectedVelocity *= reflectionSign;
        cellVelocitiesOut[index] = advectedVelocity;
    } else cellVelocitiesOut[index] = velocity;
}