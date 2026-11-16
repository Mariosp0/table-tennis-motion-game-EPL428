"""GLSL 330 shaders. Colours come in as sRGB; lighting is done in linear space,
tone-mapped (ACES fit) and encoded back to sRGB in the fragment shader."""

LIGHTING = """
uniform vec3 u_cam;
uniform vec3 u_light_dir;      // direction the key light travels
uniform vec3 u_light_col;
uniform vec3 u_sky;
uniform vec3 u_ground;
uniform vec3 u_rim_col;
uniform vec3 u_pool_center;
uniform float u_pool_radius;
uniform vec3 u_pool_col;
uniform float u_exposure;
uniform sampler2DShadow u_shadow;
uniform mat4 u_light_vp;
uniform float u_shadow_on;

vec3 to_linear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 to_srgb(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }

vec3 tonemap(vec3 x) {
    // linear up to 0.75, then a soft shoulder towards 1.0 (keeps albedo colours true)
    vec3 t = max(x - 0.75, 0.0);
    return min(x, vec3(0.75)) + t / (1.0 + t * 4.0);
}

float shadow_at(vec3 wpos, vec3 n) {
    if (u_shadow_on < 0.5) return 1.0;
    float ndl = max(dot(n, -u_light_dir), 0.0);
    vec3 offset = n * (0.006 + 0.012 * (1.0 - ndl));
    vec4 lp = u_light_vp * vec4(wpos + offset, 1.0);
    vec3 p = lp.xyz / lp.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow, 0));
    float z = p.z - 0.0008;
    float s = texture(u_shadow, vec3(p.xy + vec2(-0.7, -0.7) * texel, z))
            + texture(u_shadow, vec3(p.xy + vec2(0.7, -0.7) * texel, z))
            + texture(u_shadow, vec3(p.xy + vec2(-0.7, 0.7) * texel, z))
            + texture(u_shadow, vec3(p.xy + vec2(0.7, 0.7) * texel, z));
    return s * 0.25;
}

vec3 shade(vec3 albedo_srgb, vec3 wpos, vec3 n, float spec_k, float shininess, float emissive) {
    vec3 albedo = to_linear(albedo_srgb);
    vec3 N = normalize(n);
    vec3 L = -u_light_dir;
    vec3 V = normalize(u_cam - wpos);
    if (dot(N, V) < -0.2) N = -N;                 // thin double-sided surfaces
    float ndl = max(dot(N, L), 0.0);
    float sh = shadow_at(wpos, N);
    vec3 hemi = mix(u_ground, u_sky, N.z * 0.5 + 0.5);
    float d = length(wpos.xy - u_pool_center.xy) / u_pool_radius;
    float pool = clamp(1.0 - d * d, 0.0, 1.0);
    vec3 col = albedo * (u_light_col * ndl * sh + hemi + u_pool_col * pool);
    vec3 H = normalize(L + V);
    col += u_light_col * spec_k * pow(max(dot(N, H), 0.0), shininess) * sh;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    col += u_rim_col * rim * (0.4 + 0.6 * clamp(N.z * 0.5 + 0.5, 0.0, 1.0));
    col += albedo * emissive;
    return col;
}

vec4 finish(vec3 lin, float alpha) {
    return vec4(to_srgb(tonemap(lin * u_exposure)), alpha);
}
"""

STATIC_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_col;
in vec2 in_mat;
uniform mat4 u_vp;
out vec3 v_pos;
out vec3 v_norm;
out vec3 v_col;
out vec2 v_mat;
void main() {
    v_pos = in_pos;
    v_norm = in_norm;
    v_col = in_col;
    v_mat = in_mat;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

STATIC_FS = """
#version 330
in vec3 v_pos;
in vec3 v_norm;
in vec3 v_col;
in vec2 v_mat;
out vec4 f_color;
""" + LIGHTING + """
void main() {
    vec3 c = shade(v_col, v_pos, v_norm, v_mat.x, 40.0, v_mat.y);
    f_color = finish(c, 1.0);
}
"""

ELLIP_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in mat4 i_model;
in vec4 i_col;
in vec4 i_par;          // specular, shininess, emissive, pattern
uniform mat4 u_vp;
out vec3 v_pos;
out vec3 v_norm;
out vec3 v_obj;
out vec4 v_col;
out vec4 v_par;
void main() {
    vec4 wp = i_model * vec4(in_pos, 1.0);
    mat3 m3 = mat3(i_model);
    v_norm = normalize(transpose(inverse(m3)) * in_norm);
    v_pos = wp.xyz;
    v_obj = in_pos;
    v_col = i_col;
    v_par = i_par;
    gl_Position = u_vp * wp;
}
"""

ELLIP_FS = """
#version 330
in vec3 v_pos;
in vec3 v_norm;
in vec3 v_obj;
in vec4 v_col;
in vec4 v_par;
uniform float u_alpha;
out vec4 f_color;
""" + LIGHTING + """
void main() {
    vec3 albedo = v_col.rgb;
    if (v_par.w > 0.5 && v_par.w < 1.5) {          // ball: a darker seam band that turns with the spin
        float band = smoothstep(0.16, 0.10, abs(v_obj.z));
        albedo = mix(albedo, albedo * vec3(0.78, 0.62, 0.5), band);
    }
    vec3 c = shade(albedo, v_pos, v_norm, v_par.x, v_par.y, v_par.z);
    f_color = finish(c, v_col.a * u_alpha);
}
"""

LIMB_VS = """
#version 330
in vec3 in_p;           // theta, s, end
in vec4 i_a;            // p0, r0
in vec4 i_b;            // p1, r1
in vec4 i_col;
in vec4 i_par;
uniform mat4 u_vp;
out vec3 v_pos;
out vec3 v_norm;
out vec4 v_col;
out vec4 v_par;
void main() {
    vec3 p0 = i_a.xyz, p1 = i_b.xyz;
    float r0 = i_a.w, r1 = i_b.w;
    vec3 d = p1 - p0;
    float L = max(length(d), 1e-5);
    vec3 ax = d / L;
    vec3 up = abs(ax.z) < 0.95 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 u = normalize(cross(up, ax));
    vec3 v = cross(ax, u);
    float sphi = clamp((r0 - r1) / L, -0.95, 0.95);
    float phi = asin(sphi);
    float th = in_p.x, s = in_p.y;
    bool e0 = in_p.z < 0.5;
    float lat = e0 ? mix(-1.5707963, phi, s) : mix(phi, 1.5707963, s);
    vec3 dir = cos(lat) * (cos(th) * u + sin(th) * v) + sin(lat) * ax;
    vec3 wp = (e0 ? p0 : p1) + (e0 ? r0 : r1) * dir;
    v_pos = wp;
    v_norm = dir;
    v_col = i_col;
    v_par = i_par;
    gl_Position = u_vp * vec4(wp, 1.0);
}
"""

LIMB_FS = """
#version 330
in vec3 v_pos;
in vec3 v_norm;
in vec4 v_col;
in vec4 v_par;
uniform float u_alpha;
out vec4 f_color;
""" + LIGHTING + """
void main() {
    vec3 c = shade(v_col.rgb, v_pos, v_norm, v_par.x, v_par.y, v_par.z);
    f_color = finish(c, v_col.a * u_alpha);
}
"""

PADDLE_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in float in_mat;
uniform mat4 u_vp;
uniform mat4 u_model;
out vec3 v_pos;
out vec3 v_norm;
out float v_mat;
out vec3 v_obj;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_pos = wp.xyz;
    v_norm = normalize(mat3(u_model) * in_norm);
    v_mat = in_mat;
    v_obj = in_pos;
    gl_Position = u_vp * wp;
}
"""

PADDLE_FS = """
#version 330
in vec3 v_pos;
in vec3 v_norm;
in float v_mat;
in vec3 v_obj;
uniform vec3 u_front;
uniform vec3 u_back;
uniform vec3 u_wood;
uniform vec3 u_handle;
uniform float u_alpha;
uniform float u_hide;      // x-ray pass: skip this material (the face turned away), -1 = none
out vec4 f_color;
""" + LIGHTING + """
void main() {
    if (u_hide > -0.5 && abs(v_mat - u_hide) < 0.5) discard;
    vec3 albedo;
    float spec, shin;
    if (v_mat < 0.5) { albedo = u_front; spec = 0.18; shin = 18.0; }
    else if (v_mat < 1.5) { albedo = u_back; spec = 0.22; shin = 22.0; }
    else if (v_mat < 2.5) { albedo = u_wood; spec = 0.25; shin = 30.0; }
    else {
        // handle: wood with a few darker grain stripes
        float g = 0.5 + 0.5 * sin(v_obj.x * 900.0 + v_obj.y * 40.0);
        albedo = mix(u_handle, u_handle * 0.8, g * 0.35);
        spec = 0.3; shin = 28.0;
    }
    vec3 c = shade(albedo, v_pos, v_norm, spec, shin, 0.0);
    f_color = finish(c, u_alpha);
}
"""

FLAT_VS = """
#version 330
in vec3 in_p;           // annulus: (angle, edge, 0); plain: (x, y, 2)
in mat4 i_model;
in vec4 i_col;
in vec4 i_par;          // x: inner radius ratio for the annulus
uniform mat4 u_vp;
out vec4 v_col;
void main() {
    vec3 lp;
    if (in_p.z < 1.5) {
        float r = mix(i_par.x, 1.0, in_p.y);
        lp = vec3(cos(in_p.x) * r, sin(in_p.x) * r, 0.0);
    } else {
        lp = vec3(in_p.x, in_p.y, 0.0);
    }
    v_col = i_col;
    gl_Position = u_vp * i_model * vec4(lp, 1.0);
}
"""

FLAT_FS = """
#version 330
in vec4 v_col;
out vec4 f_color;
void main() { f_color = v_col; }
"""

NET_VS = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_vp;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_vp * u_model * vec4(in_pos, 1.0);
}
"""

NET_FS = """
#version 330
in vec2 v_uv;
uniform vec2 u_cells;
out vec4 f_color;
void main() {
    vec2 g = fract(v_uv * u_cells);
    vec2 w = fwidth(v_uv * u_cells) * 1.2;
    float lx = 1.0 - smoothstep(0.0, w.x + 0.06, min(g.x, 1.0 - g.x));
    float ly = 1.0 - smoothstep(0.0, w.y + 0.06, min(g.y, 1.0 - g.y));
    float line = max(lx, ly);
    float a = 0.10 + 0.55 * line;
    f_color = vec4(vec3(0.93, 0.94, 0.97), a);
}
"""

DECAL_VS = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_vp;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_vp * u_model * vec4(in_pos, 1.0);
}
"""

DECAL_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec4 u_tint;
out vec4 f_color;
void main() {
    vec4 t = texture(u_tex, vec2(v_uv.x, 1.0 - v_uv.y));
    f_color = vec4(t.rgb * u_tint.rgb, t.a * u_tint.a);
}
"""

CROWD_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in float in_part;
in vec4 i_pos;          // x, y, z, yaw
in vec4 i_shirt;        // rgb, phase
in vec4 i_skin;         // rgb, k (personality: who jumps / raises arms)
uniform mat4 u_vp;
uniform float u_time;
uniform float u_excite;
out vec3 v_pos;
out vec3 v_norm;
out vec3 v_col;
void main() {
    vec3 p = in_pos;
    vec3 n = in_norm;
    float k = i_skin.w;
    float phase = i_shirt.w;
    int part = int(in_part + 0.5);
    bool arm = part == 2 || part == 3 || part == 12 || part == 13;
    if (arm) {
        float raise = (u_excite > 0.35 && k < 0.55) ? clamp((u_excite - 0.35) / 0.5, 0.0, 1.0) * 2.7 : 0.0;
        raise += raise > 0.01 ? sin(u_time * 9.0 + phase) * 0.25 : 0.0;
        // calm crowd: hands on laps, a little idle sway
        float side = (part == 2 || part == 12) ? -1.0 : 1.0;
        vec3 pivot = vec3(side * 0.175, 0.0, 0.41);
        vec3 q = p - pivot;
        float c = cos(raise), s = sin(raise);
        q = vec3(q.x, c * q.y - s * q.z, s * q.y + c * q.z);
        n = vec3(n.x, c * n.y - s * n.z, s * n.y + c * n.z);
        p = pivot + q;
    }
    float jump = (k < 0.8) ? u_excite * max(0.0, sin(u_time * 10.0 + phase)) * 0.10 : 0.0;
    float sway = sin(u_time * 1.3 + phase * 2.0) * 0.015;
    if (part != 6) { p.z += jump; p.x += sway * (p.z + 0.1); }
    float cy = cos(i_pos.w), sy = sin(i_pos.w);
    vec3 wp = vec3(cy * p.x - sy * p.y, sy * p.x + cy * p.y, p.z) + i_pos.xyz;
    vec3 wn = vec3(cy * n.x - sy * n.y, sy * n.x + cy * n.y, n.z);
    vec3 col;
    if (part == 1 || part == 12 || part == 13) col = i_skin.rgb;
    else if (part == 5) col = vec3(0.10, 0.07, 0.05) + vec3(0.25, 0.18, 0.08) * fract(phase * 3.7);
    else if (part == 6) col = vec3(0.16, 0.18, 0.24) + vec3(0.12) * fract(phase * 1.9);
    else col = i_shirt.rgb;
    v_pos = wp;
    v_norm = wn;
    v_col = col;
    gl_Position = u_vp * vec4(wp, 1.0);
}
"""

CROWD_FS = """
#version 330
in vec3 v_pos;
in vec3 v_norm;
in vec3 v_col;
out vec4 f_color;
""" + LIGHTING + """
void main() {
    vec3 c = shade(v_col, v_pos, v_norm, 0.05, 12.0, 0.0);
    f_color = finish(c * 0.92, 1.0);
}
"""

OVERLAY_VS = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
uniform vec4 u_rect;    // x0, y0, x1, y1 in NDC
out vec2 v_uv;
void main() {
    vec2 p = mix(u_rect.xy, u_rect.zw, in_pos * 0.5 + 0.5);
    v_uv = in_uv;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

OVERLAY_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_flip;
out vec4 f_color;
void main() {
    vec2 uv = vec2(v_uv.x, u_flip > 0.5 ? 1.0 - v_uv.y : v_uv.y);
    f_color = texture(u_tex, uv);     // premultiplied alpha
}
"""

DEPTH_FS = """
#version 330
void main() { }
"""
