#include <math.h>
#include <stdint.h>

/* Nearest point wins. Vertex Z stores reciprocal perspective depth. */
void rasterize(const float *vertices, const uint8_t *colors, const uint8_t *ids,
               int count, int width, int height, float *depth, uint8_t *image, uint8_t *labels) {
    for (int i = 0; i < count; i++) {
        const float *a = vertices + 9*i, *b = a+3, *c = b+3;
        const float ux = b[0]-a[0], uy = b[1]-a[1], vx = c[0]-a[0], vy = c[1]-a[1];
        const float area = ux*vy - uy*vx;
        if (fabsf(area) < 0.00001f) continue;
        int x0 = (int)fmaxf(0, floorf(fminf(a[0], fminf(b[0], c[0]))));
        int y0 = (int)fmaxf(0, floorf(fminf(a[1], fminf(b[1], c[1]))));
        int x1 = (int)fminf(width-1, ceilf(fmaxf(a[0], fmaxf(b[0], c[0]))));
        int y1 = (int)fminf(height-1, ceilf(fmaxf(a[1], fmaxf(b[1], c[1]))));
        const float ds = vy/area, dt = -uy/area;
        const uint8_t *color = colors+3*i;
        for (int y = y0; y <= y1; y++) {
            const float cy = y+.5f-a[1], cx = x0+.5f-a[0];
            float s = (cx*vy-cy*vx)/area, t = (ux*cy-uy*cx)/area;
            for (int x = x0; x <= x1; x++, s+=ds, t+=dt) {
                if (s < -.0001f || t < -.0001f || s+t > 1.0001f) continue;
                const int j = y*width+x;
                const float q = a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]);
                if (q <= depth[j]) continue;
                depth[j] = q;
                image[j*3] = color[0];
                image[j*3+1] = color[1];
                image[j*3+2] = color[2];
                labels[j] = ids[i];
            }
        }
    }
}
