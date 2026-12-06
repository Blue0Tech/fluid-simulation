import final_common;

// trilinear fluid colour, skipping solid (sphere) cells
bool samCol(float3 p, uint3 dims, float3 gridStart, float3 h,
    StructuredBuffer<float4> cols, StructuredBuffer<int> blocked,
    out float4 result)
{
    float3 q = (p - gridStart) / h - 0.5;
    int3 base = (int3)floor(q);
    float3 f = q - float3(base);
    result = 0;
    float wsum = 0;
    for (int z = 0; z <= 1; z++)
    for (int y = 0; y <= 1; y++)
    for (int x = 0; x <= 1; x++)
    {
        int3 c = base + int3(x, y, z);
        if (any(c < 0) || any(c >= int3(dims))) continue;
        uint idx = c.x + dims.x * (c.y + dims.y * c.z);
        if (blocked[idx] >= 0) continue;
        float3 w = float3(x == 0 ? 1 - f.x : f.x,
                          y == 0 ? 1 - f.y : f.y,
                          z == 0 ? 1 - f.z : f.z);
        float wt = w.x * w.y * w.z;
        result += cols[idx] * wt;
        wsum += wt;
    }
    if (wsum < 1e-6) return false;
    result /= wsum;
    return true;
}

// analytic ray/sphere: returns false on miss, else near/far distances
bool raySphere(float3 ro, float3 rd, Sphere s, out float t0, out float t1)
{
    float3 oc = ro - s.center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - s.radius * s.radius;
    float disc = b * b - c;
    t0 = 0; t1 = 0;
    if (disc < 0) return false;
    float r = sqrt(disc);
    t0 = -b - r;
    t1 = -b + r;
    return t1 > 0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void paint_cols(uint3 tid : SV_DispatchThreadID,
    uniform uint3 containerDimensions,
    uniform float3 gridStart,
    uniform float3 cellSize,
    StructuredBuffer<float4> cellColors,
    uniform uint numSpheres,
    StructuredBuffer<Sphere> spheres,
    StructuredBuffer<int> cellBlocked,
    uniform float4x4 invViewProj,
    uniform float3 camPos,
    uniform float3 lightDir,
    RWTexture2D<float4> image)
{
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) return;
    uint2 px = tid.xy;

    // ray through pixel centre (y flipped: row 0 is the top of the image)
    float2 ndc = float2((px.x + 0.5) / width * 2.0 - 1.0,
                        1.0 - (px.y + 0.5) / height * 2.0);
    float4 pf = mul(invViewProj, float4(ndc, 0.5, 1.0)); // ndc z=1 is infinity with this projection
    float3 far = pf.xyz / pf.w;
    float3 ro = camPos;
    float3 rd = normalize(far - ro);

    // intersect the ray with the fluid grid's bounding box
    float3 bmin = gridStart;
    float3 bmax = gridStart + float3(containerDimensions) * cellSize;
    float3 inv = 1.0 / (rd + float3(
        abs(rd.x) < 1e-8 ? 1e-8 : 0, abs(rd.y) < 1e-8 ? 1e-8 : 0, abs(rd.z) < 1e-8 ? 1e-8 : 0));
    float3 ta = (bmin - ro) * inv;
    float3 tb = (bmax - ro) * inv;
    float tNear = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), max(min(ta.z, tb.z), 0.0));
    float tFar = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    bool hitsGrid = containerDimensions.x > 0 && containerDimensions.y > 0
                 && containerDimensions.z > 0 && tFar > tNear;

    // front-to-back compositing, premultiplied colour
    float3 accum = 0;
    float trans = 1.0;

    // spheres may poke out of the grid, so march the union of grid + sphere extents.
    float tStart = hitsGrid ? tNear : 1e30;
    float tEnd = hitsGrid ? tFar : -1e30;
    for (uint k = 0; k < numSpheres; k++)
    {
        float a, b;
        if (raySphere(ro, rd, spheres[k], a, b))
        {
            tStart = min(tStart, max(a, 0.0));
            tEnd = max(tEnd, b);
        }
    }

    if (tEnd > tStart)
    {
        float h = min(cellSize.x, min(cellSize.y, cellSize.z));
        float stepLen = 0.5 * h;
        int maxSteps = 2048;
        float t = tStart;
        for (int i = 0; i < maxSteps && t < tEnd && trans > 0.01; i++)
        {
            float tNext = min(t + stepLen, tEnd);
            float tMid = 0.5 * (t + tNext);
            float3 p = ro + rd * tMid;

            // sphere surface entered during this step? shade it and composite
            bool inside = false;
            for (uint k = 0; k < numSpheres; k++)
            {
                Sphere s = spheres[k];
                float a, b;
                if (!raySphere(ro, rd, s, a, b)) continue;
                if (a >= t && a < tNext)
                {
                    float3 n = normalize(ro + rd * a - s.center);
                    float shade = 0.35 + 0.65 * saturate(dot(n, lightDir));
                    float al = saturate(s.color.a);
                    accum += trans * al * s.color.rgb * shade;
                    trans *= 1.0 - al;
                }
                if (tMid > a && tMid < b) inside = true;
            }

            // fluid contribution (skipped while inside a solid sphere)
            if (!inside && hitsGrid && tMid >= tNear && tMid <= tFar)
            {
                float4 c;
                if (samCol(p, containerDimensions, gridStart, cellSize,
                           cellColors, cellBlocked, c))
                {
                    // cell alpha = opacity per cell-length, made step-size independent
                    float a0 = clamp(c.a, 0.0, 0.999);
                    float aStep = 1.0 - pow(1.0 - a0, (tNext - t) / h);
                    accum += trans * aStep * c.rgb;
                    trans *= 1.0 - aStep;
                }
            }
            t = tNext;
        }
    }

    // composite over whatever the raster pass already drew (static colliders / clear colour)
    float4 bg = image[px];
    image[px] = float4(accum + trans * bg.rgb, 1.0);
}
