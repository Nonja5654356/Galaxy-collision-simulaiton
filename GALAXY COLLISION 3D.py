import scipy.constants as const
import numpy as np
import random
import math
import time
import cv2
import os

from numba import njit, prange

##### CONFIG #####
hay_estelas = False
trail_length = 5
theta_bh = 0.5
SAVE_VIDEO = True
FPS = 120
VIDEO_WIDTH = 1000
VIDEO_HEIGHT = 1000
camera_offset_current = np.zeros(3)
camera_offset_target = np.zeros(3)

##### NUMBA FUNCTIONS #####
@njit
def get_octant(pos_x, pos_y, pos_z, center_x, center_y, center_z):
    dx = pos_x - center_x
    dy = pos_y - center_y
    dz = pos_z - center_z
    
    octant = 0
    if dx >= 0: octant |= 4
    if dy >= 0: octant |= 2
    if dz >= 0: octant |= 1
    
    return octant

@njit
def get_child_center_3d(center_x, center_y, center_z, size, octant):
    quarter = size / 4
    
    x_offset = quarter if (octant & 4) else -quarter
    y_offset = quarter if (octant & 2) else -quarter
    z_offset = quarter if (octant & 1) else -quarter
    
    return center_x + x_offset, center_y + y_offset, center_z + z_offset

@njit
def build_octree_numba(positions, masses, active_indices,
                       node_center, node_size, node_mass, node_com,
                       node_children, node_body_idx, node_is_leaf):
    n_active = len(active_indices)
    if n_active == 0:
        return 0
    
    min_x = positions[active_indices[0], 0]
    max_x = min_x
    min_y = positions[active_indices[0], 1]
    max_y = min_y
    min_z = positions[active_indices[0], 2]
    max_z = min_z
    
    for i in range(1, n_active):
        idx = active_indices[i]
        x, y, z = positions[idx, 0], positions[idx, 1], positions[idx, 2]
        if x < min_x: min_x = x
        if x > max_x: max_x = x
        if y < min_y: min_y = y
        if y > max_y: max_y = y
        if z < min_z: min_z = z
        if z > max_z: max_z = z
    
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    center_z = (min_z + max_z) / 2
    size = max(max_x - min_x, max_y - min_y, max_z - min_z) * 1.2
    size = max(size, 1e10)
    
    node_center[0, 0] = center_x
    node_center[0, 1] = center_y
    node_center[0, 2] = center_z
    node_size[0] = size
    node_mass[0] = 0.0
    node_com[0, :] = 0.0
    node_children[0, :] = -1
    node_body_idx[0] = -1
    node_is_leaf[0] = True
    
    next_node_idx = 1
    
    for i in range(n_active):
        body_idx = active_indices[i]
        pos_x = positions[body_idx, 0]
        pos_y = positions[body_idx, 1]
        pos_z = positions[body_idx, 2]
        mass = masses[body_idx]
        
        current = 0
        
        while True:
            old_mass = node_mass[current]
            new_mass = old_mass + mass
            
            if old_mass == 0:
                node_mass[current] = mass
                node_com[current, 0] = pos_x
                node_com[current, 1] = pos_y
                node_com[current, 2] = pos_z
            else:
                node_com[current, 0] = (old_mass * node_com[current, 0] + mass * pos_x) / new_mass
                node_com[current, 1] = (old_mass * node_com[current, 1] + mass * pos_y) / new_mass
                node_com[current, 2] = (old_mass * node_com[current, 2] + mass * pos_z) / new_mass
                node_mass[current] = new_mass
            
            if node_is_leaf[current]:
                if node_body_idx[current] == -1:
                    node_body_idx[current] = body_idx
                    break
                else:
                    old_body = node_body_idx[current]
                    old_pos_x = positions[old_body, 0]
                    old_pos_y = positions[old_body, 1]
                    old_pos_z = positions[old_body, 2]
                    old_mass_body = masses[old_body]
                    
                    node_is_leaf[current] = False
                    node_body_idx[current] = -1
                    
                    octant = get_octant(old_pos_x, old_pos_y, old_pos_z,
                                       node_center[current, 0],
                                       node_center[current, 1],
                                       node_center[current, 2])
                    
                    if node_children[current, octant] == -1:
                        child_idx = next_node_idx
                        next_node_idx += 1
                        
                        cx, cy, cz = get_child_center_3d(
                            node_center[current, 0],
                            node_center[current, 1],
                            node_center[current, 2],
                            node_size[current], octant)
                        
                        node_center[child_idx, 0] = cx
                        node_center[child_idx, 1] = cy
                        node_center[child_idx, 2] = cz
                        node_size[child_idx] = node_size[current] / 2
                        node_mass[child_idx] = 0.0
                        node_com[child_idx, :] = 0.0
                        node_children[child_idx, :] = -1
                        node_body_idx[child_idx] = -1
                        node_is_leaf[child_idx] = True
                        
                        node_children[current, octant] = child_idx
                    
                    child_current = node_children[current, octant]
                    node_mass[child_current] = old_mass_body
                    node_com[child_current, 0] = old_pos_x
                    node_com[child_current, 1] = old_pos_y
                    node_com[child_current, 2] = old_pos_z
                    node_body_idx[child_current] = old_body
                    
                    octant_new = get_octant(pos_x, pos_y, pos_z,
                                           node_center[current, 0],
                                           node_center[current, 1],
                                           node_center[current, 2])
                    
                    if node_children[current, octant_new] == -1:
                        child_idx = next_node_idx
                        next_node_idx += 1
                        
                        cx, cy, cz = get_child_center_3d(
                            node_center[current, 0],
                            node_center[current, 1],
                            node_center[current, 2],
                            node_size[current], octant_new)
                        
                        node_center[child_idx, 0] = cx
                        node_center[child_idx, 1] = cy
                        node_center[child_idx, 2] = cz
                        node_size[child_idx] = node_size[current] / 2
                        node_mass[child_idx] = mass
                        node_com[child_idx, 0] = pos_x
                        node_com[child_idx, 1] = pos_y
                        node_com[child_idx, 2] = pos_z
                        node_children[child_idx, :] = -1
                        node_body_idx[child_idx] = body_idx
                        node_is_leaf[child_idx] = True
                        
                        node_children[current, octant_new] = child_idx
                        break
                    else:
                        current = node_children[current, octant_new]
            else:
                octant = get_octant(pos_x, pos_y, pos_z,
                                   node_center[current, 0],
                                   node_center[current, 1],
                                   node_center[current, 2])
                
                if node_children[current, octant] == -1:
                    child_idx = next_node_idx
                    next_node_idx += 1
                    
                    cx, cy, cz = get_child_center_3d(
                        node_center[current, 0],
                        node_center[current, 1],
                        node_center[current, 2],
                        node_size[current], octant)
                    
                    node_center[child_idx, 0] = cx
                    node_center[child_idx, 1] = cy
                    node_center[child_idx, 2] = cz
                    node_size[child_idx] = node_size[current] / 2
                    node_mass[child_idx] = mass
                    node_com[child_idx, 0] = pos_x
                    node_com[child_idx, 1] = pos_y
                    node_com[child_idx, 2] = pos_z
                    node_children[child_idx, :] = -1
                    node_body_idx[child_idx] = body_idx
                    node_is_leaf[child_idx] = True
                    
                    node_children[current, octant] = child_idx
                    break
                else:
                    current = node_children[current, octant]
    
    return next_node_idx

@njit(parallel=True)
def compute_forces_numba_3d(positions, masses, active_indices,
                            node_center, node_size, node_mass, node_com,
                            node_children, node_body_idx, node_is_leaf,
                            n_nodes, theta_param, epsilon, G_const,
                            accelerations):
    n_active = len(active_indices)
    
    for i in prange(n_active):
        body_idx = active_indices[i]
        pos_x = positions[body_idx, 0]
        pos_y = positions[body_idx, 1]
        pos_z = positions[body_idx, 2]
        
        ax = 0.0
        ay = 0.0
        az = 0.0
        
        stack = np.zeros(1000, dtype=np.int32)
        stack[0] = 0
        stack_ptr = 1
        
        while stack_ptr > 0:
            stack_ptr -= 1
            node_idx = stack[stack_ptr]
            
            if node_idx >= n_nodes:
                continue
            
            dx = node_com[node_idx, 0] - pos_x
            dy = node_com[node_idx, 1] - pos_y
            dz = node_com[node_idx, 2] - pos_z
            r = math.sqrt(dx*dx + dy*dy + dz*dz)
            
            if r < 1e-10:
                continue
            
            if node_is_leaf[node_idx] or (node_size[node_idx] / r < theta_param):
                r_soft = math.sqrt(r*r + epsilon*epsilon)
                force_mag = G_const * node_mass[node_idx] / (r_soft * r_soft * r_soft)
                ax += force_mag * dx
                ay += force_mag * dy
                az += force_mag * dz
            else:
                for child_oct in range(8):
                    child_idx = node_children[node_idx, child_oct]
                    if child_idx != -1:
                        stack[stack_ptr] = child_idx
                        stack_ptr += 1
        
        accelerations[body_idx, 0] = ax
        accelerations[body_idx, 1] = ay
        accelerations[body_idx, 2] = az


def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

@njit
def rotate_v3d(x, y, z, vx, vy, vz, angle_degrees):
    angle = np.radians(angle_degrees)
    c = np.cos(angle)
    s = np.sin(angle)
    new_y = y * c - z * s
    new_z = y * s + z * c
    new_vy = vy * c - vz * s
    new_vz = vy * s + vz * c
    return x, new_y, new_z, vx, new_vy, new_vz

##### PARAMETERS #####
N = 80000
central_mass = 8.5e36
min_m = 1e34
max_m = 5e34
disk_radius = 5e20
scale_radius = 0.8e20
v_max = 2.4e5
z_thickness = 3e19
r_min = 2e18
escape_threshold = 1e24
epsilon = 2e19#1.5e19
G = const.G
frames=20000
n = 2e21  # View bounds

# Collision parameters
separation_x = -8e20
separation_y = -3.5e20
separation_z = -4e20

#### INITIALIZE ARRAYS FOR BOTH GALAXIES ####
total_bodies = (N + 1) * 2

m = np.zeros(total_bodies)
p = np.zeros((total_bodies, 3))
v = np.zeros((total_bodies, 3))
a = np.zeros((total_bodies, 3))
colors_rgb = np.zeros((total_bodies, 3))
sizes = np.zeros(total_bodies)

black_hole_idx = 0
black_hole_indices = {0}

##### GENERATE FIRST GALAXY #####
print("Generating first galaxy...")
import matplotlib.pyplot as plt
colormap = plt.get_cmap('RdYlBu')

# First black hole
m[0] = central_mass
p[0] = [5e20, 5e20, -5e20]
v[0] = [-1.2e5, -6e4, 1e4]
a[0] = [0, 0, 0]
colors_rgb[0] = [1.0, 0.84, 0.0]
sizes[0] = 50

# First galaxy stars
for i in range(1, N + 1):
    mass = random.uniform(min_m, max_m)
    m[i] = mass
    m_norm = (mass - min_m) / (max_m - min_m)
    
    u = random.uniform(0.005, 1.0)
    r = -scale_radius * 4 * math.log(u)
    if r > disk_radius * 1.2:
        r = disk_radius * random.uniform(0.4, 1.0)
    r = max(r, r_min)
    
    theta_angle = random.uniform(0, 2 * math.pi)
    x = r * math.cos(theta_angle)
    y = r * math.sin(theta_angle)
    z = random.gauss(0, z_thickness * (1 - r/disk_radius))
    
    v_eq = math.sqrt((G * central_mass / r) + (v_max**2 * r / (r + scale_radius)))
    v_circular = v_eq * (1 + random.uniform(-0.05, 0.05))
    vx = -v_circular * math.sin(theta_angle)
    vy = v_circular * math.cos(theta_angle)
    vz = random.gauss(0, v_circular * 0.02)
    
    x, y, z, vx, vy, vz = rotate_v3d(x, y, z, vx, vy, vz, 25)
    
    p[i] = [x +5e20, y+5e20, z-5e20]
    v[i] = [vx+v[0][0],vy+v[0][1],vz+v[0][2]]
    
    color = colormap(1 - m_norm)
    colors_rgb[i] = color[:3]
    sizes[i] = (0.5 + m_norm * 3.5)**2
    if i<N:
        print(f"  {i}/{N} particles ({i/N*100:.1f}%)", end="\r")
    else:
        print(f"  {i}/{N} particles ({i/N*100:.1f}%)")
##### GENERATE SECOND GALAXY #####
print("Generating second galaxy...")

black_hole_idx_2 = N + 1
black_hole_indices.add(black_hole_idx_2)

# Second black hole (slightly more massive)
m[black_hole_idx_2] = central_mass * 1.2
p[black_hole_idx_2] = [separation_x, separation_y, separation_z]
v[black_hole_idx_2] = [1.2e5, 4e4, -2e4]
colors_rgb[black_hole_idx_2] = [1.0, 0.84, 0.0]
sizes[black_hole_idx_2] = 60

# Second galaxy stars
for i in range(black_hole_idx_2 + 1, total_bodies):
    mass = random.uniform(min_m, max_m)
    m[i] = mass
    m_norm = (mass - min_m) / (max_m - min_m)
    
    u = random.uniform(0.005, 1.0)
    r = -scale_radius * 4 * math.log(u)
    if r > disk_radius * 1.2:
        r = disk_radius * random.uniform(0.4, 1.0)
    r = max(r, r_min)
    
    theta_angle = random.uniform(0, 2 * math.pi)
    x = r * math.cos(theta_angle)
    y = r * math.sin(theta_angle)
    z = random.gauss(0, z_thickness * (1 - r/disk_radius))
    
    v_eq = math.sqrt((G * central_mass * 1.2 / r) + (v_max**2 * r / (r + scale_radius)))
    v_circular = v_eq * (1 + random.uniform(-0.05, 0.05))
    vx = -v_circular * math.sin(theta_angle)
    vy = v_circular * math.cos(theta_angle)
    vz = random.gauss(0, v_circular * 0.02)
    
    # Rotate second galaxy differently
    x, y, z, vx, vy, vz = rotate_v3d(x, y, z, vx, vy, vz, -45)
    
    # Offset from second black hole
    p[i] = [x + separation_x, y + separation_y, z + separation_z]
    v[i] = [vx+v[black_hole_idx_2][0],vy+v[black_hole_idx_2][1],vz+v[black_hole_idx_2][2]]
    
    color = colormap(1 - m_norm)
    colors_rgb[i] = color[:3]
    sizes[i] = (0.5 + m_norm * 3.5)**2
    
    idx_offset = i - black_hole_idx_2
    if idx_offset<N:
        print(f"  {idx_offset}/{N} particles ({idx_offset/N*100:.1f}%)", end="\r")
    else:
        print(f"  {idx_offset}/{N} particles ({idx_offset/N*100:.1f}%)")

print(f"\nTotal bodies: {total_bodies} ({len(black_hole_indices)} black holes)")

##### PRE-COMPUTE COLORS IN BGR FORMAT #####
colors_bgr_pre = np.array([
    (colors_rgb[i][::-1] * 255).astype(np.uint8) 
    for i in range(total_bodies)
])

##### PREALLOCATE OCTREE ARRAYS #####
max_nodes = total_bodies * 25
node_center = np.zeros((max_nodes, 3))
node_size = np.zeros(max_nodes)
node_mass = np.zeros(max_nodes)
node_com = np.zeros((max_nodes, 3))
node_children = np.zeros((max_nodes, 8), dtype=np.int32)
node_body_idx = np.zeros(max_nodes, dtype=np.int32)
node_is_leaf = np.zeros(max_nodes, dtype=np.bool_)

active_bodies = set(range(total_bodies))

##### TRAILS #####
if hay_estelas:
    from collections import deque
    trails = [deque(maxlen=trail_length) for _ in range(total_bodies)]
else:
    trails = None

##### SETUP OPENCV VIDEO WRITER #####
frame_count = 0

if SAVE_VIDEO:
    filename = 'galaxy_collision.mp4'
    counter = 1
    while os.path.exists(filename):
        filename = f'galaxy_collision_{counter}.mp4'
        counter += 1
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(filename, fourcc, FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    print(f"Saving to {filename}...")
    start_time = time.time()

##### RENDERING PARAMETERS #####
scale = VIDEO_WIDTH / (2 * n)
offset_x = VIDEO_WIDTH / 2
offset_y = VIDEO_HEIGHT / 2
camera_distance = n * 2.5

##### PHYSICS AND RENDERING FUNCTIONS #####
def merge_black_holes(p1_idx, p2_idx, positions, velocities, masses):
    merge_distance = 4.5e19
    
    r_vec = positions[p1_idx] - positions[p2_idx]
    distance = np.linalg.norm(r_vec)
    
    if distance < merge_distance:
        m1 = masses[p1_idx]
        m2 = masses[p2_idx]
        total_mass = m1 + m2
        
        new_pos = (m1 * positions[p1_idx] + m2 * positions[p2_idx]) / total_mass
        
        new_vel = (m1 * velocities[p1_idx] + m2 * velocities[p2_idx]) / total_mass
        
        positions[p1_idx] = new_pos
        velocities[p1_idx] = new_vel
        masses[p1_idx] = total_mass
        
        sizes[p1_idx] = sizes[p1_idx] * 3
        
        return True, p2_idx
    
    return False, None

def draw_grid_3d(frame, n_limit, cos_az, sin_az, cos_el, sin_el):
    grid_size = n_limit * 1.2
    steps = 11
    grid_color = (60, 60, 60)
    vals = np.linspace(-grid_size, grid_size, steps)
    
    for v in vals:
        pts_y = np.array([[v, -grid_size, 0], [v, grid_size, 0]])
        pts_x = np.array([[-grid_size, v, 0], [grid_size, v, 0]])
        
        for pts in [pts_y, pts_x]:
            x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
            
            x_rot = x * cos_az - y * sin_az
            y_rot = x * sin_az + y * cos_az
            y_rot2 = y_rot * cos_el - z * sin_el
            z_rot2 = y_rot * sin_el + z * cos_el
            
            z_off = z_rot2 + camera_distance
            if np.all(z_off > 0):
                ps = camera_distance / z_off
                xs = (x_rot * ps * scale + offset_x).astype(np.int32)
                ys = (-y_rot2 * ps * scale + offset_y).astype(np.int32)
                cv2.line(frame, (xs[0], ys[0]), (xs[1], ys[1]), grid_color, 1)

def render_frame(positions, active_set, frame_num, black_hole_indices):
    global camera_offset_current, camera_offset_target
    
    frame = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
    
    azim = -frame_num * 0.1
    elev = 75
    
    azim_rad = np.radians(azim)
    elev_rad = np.radians(elev)
    
    cos_az = np.cos(azim_rad)
    sin_az = np.sin(azim_rad)
    cos_el = np.cos(elev_rad)
    sin_el = np.sin(elev_rad)
    
    if len(black_hole_indices) == 1:
        bh_idx = list(black_hole_indices)[0]
        camera_offset_target = positions[bh_idx] * 0.9
    elif len(black_hole_indices) > 1:
        bh_list = list(black_hole_indices)
        bh_com = np.mean(positions[bh_list], axis=0)
        camera_offset_target = bh_com * 0.3
    else:
        camera_offset_target = np.zeros(3)
    
    smoothing_factor = 0.001
    camera_offset_current += (camera_offset_target - camera_offset_current) * smoothing_factor
    
    camera_offset = camera_offset_current
    
    draw_grid_3d(frame, n, cos_az, sin_az, cos_el, sin_el)
    
    active_list = list(active_set)
    if len(active_list) == 0:
        return frame
    
    pos = positions[active_list] - camera_offset
    
    x_rot = pos[:, 0] * cos_az - pos[:, 1] * sin_az
    y_rot = pos[:, 0] * sin_az + pos[:, 1] * cos_az
    y_rot2 = y_rot * cos_el - pos[:, 2] * sin_el
    z_rot2 = y_rot * sin_el + pos[:, 2] * cos_el
    
    valid = z_rot2 + camera_distance > 0
    proj_scale = np.zeros_like(z_rot2)
    proj_scale[valid] = camera_distance / (z_rot2[valid] + camera_distance)
    
    x_proj = x_rot * proj_scale
    y_proj = y_rot2 * proj_scale
    x_screen = (x_proj * scale + offset_x).astype(np.int32)
    y_screen = (-y_proj * scale + offset_y).astype(np.int32)
    
    visible = (valid & 
               (x_screen >= 0) & (x_screen < VIDEO_WIDTH) &
               (y_screen >= 0) & (y_screen < VIDEO_HEIGHT))
    visible_indices = np.array(active_list)[visible]
    depths = z_rot2[visible]
    x_vis = x_screen[visible]
    y_vis = y_screen[visible]
    proj_vis = proj_scale[visible]
    
    sort_order = np.argsort(depths)[::-1]
    
    for i in sort_order:
        idx = visible_indices[i]
        x_s = x_vis[i]
        y_s = y_vis[i]
        color_bgr = tuple(map(int, colors_bgr_pre[idx]))
        radius = max(1, int(np.sqrt(sizes[idx]) * proj_vis[i] * 0.1))
        
        if idx in black_hole_indices:
            cv2.circle(frame, (x_s, y_s), radius + 2, (0, 215, 255), -1)
            cv2.circle(frame, (x_s, y_s), radius, (0, 0, 0), -1)
        else:
            cv2.circle(frame, (x_s, y_s), radius, color_bgr, -1)
    
    if hay_estelas:
        for idx in active_set:
            if len(trails[idx]) > 1:
                trail_arr = np.array(trails[idx]) - camera_offset
                tx_rot = trail_arr[:, 0] * cos_az - trail_arr[:, 1] * sin_az
                ty_rot = trail_arr[:, 0] * sin_az + trail_arr[:, 1] * cos_az
                ty_rot2 = ty_rot * cos_el - trail_arr[:, 2] * sin_el
                tz_rot2 = ty_rot * sin_el + trail_arr[:, 2] * cos_el
                
                trail_valid = tz_rot2 + camera_distance > 0
                trail_proj = np.zeros_like(tz_rot2)
                trail_proj[trail_valid] = camera_distance / (tz_rot2[trail_valid] + camera_distance)
                
                tx_proj = tx_rot * trail_proj
                ty_proj = ty_rot2 * trail_proj
                
                tx_screen = (tx_proj * scale + offset_x).astype(np.int32)
                ty_screen = (-ty_proj * scale + offset_y).astype(np.int32)
                
                trail_vis = (trail_valid &
                            (tx_screen >= 0) & (tx_screen < VIDEO_WIDTH) &
                            (ty_screen >= 0) & (ty_screen < VIDEO_HEIGHT))
                
                if np.sum(trail_vis) > 1:
                    points = np.column_stack([tx_screen[trail_vis], ty_screen[trail_vis]])
                    color_bgr = tuple(map(int, colors_bgr_pre[idx] // 2))
                    cv2.polylines(frame, [points], False, color_bgr, 1)
    
    return frame

def animate(i):
    global a, v, p, m, active_bodies, frame_count, black_hole_indices
    dt = 2e13#7e12
    p += v*dt + 0.5*a*(dt**2)
    a_o = a.copy()
    active_array = np.array(list(active_bodies), dtype=np.int32)
    n_nodes = build_octree_numba(p, m, active_array,
                                 node_center, node_size, node_mass, node_com,
                                 node_children, node_body_idx, node_is_leaf)
    a_n = np.zeros_like(a)
    compute_forces_numba_3d(p, m, active_array,
                            node_center, node_size, node_mass, node_com,
                            node_children, node_body_idx, node_is_leaf,
                            n_nodes, theta_bh, epsilon, G, a_n)
    
    a_dark = np.zeros_like(p)
    bh_list = list(black_hole_indices)
    
    if len(bh_list) > 0:
        bh_array = np.array(bh_list)
        bh_positions = p[bh_array]
        for bh_idx in bh_array:
            r_from_bh = p - p[bh_idx]
            dist_sq = np.sum(r_from_bh**2, axis=1)
            
            dist_sq[bh_idx] = 1.0
            
            force_factor = -v_max**2 / (dist_sq + scale_radius**2)
            a_dark += r_from_bh * force_factor[:, np.newaxis]
    a_n += a_dark

    
    v += 0.5*(a_o + a_n)*dt
    a[:] = a_n
    
    if i % 50 == 0:
        com = np.sum(m[:, np.newaxis] * p, axis=0) / np.sum(m)
        r_from_com = p - com
        r_dist = np.sqrt(np.sum(r_from_com**2, axis=1))
        
        escaped = np.where(r_dist > escape_threshold)[0]
        for idx in escaped:
            if idx in active_bodies and idx not in black_hole_indices:
                active_bodies.remove(idx)
    
    if len(black_hole_indices) > 1:
        bh_list = list(black_hole_indices)
        for j in range(len(bh_list)):
            for k in range(j + 1, len(bh_list)):
                id1, id2 = bh_list[j], bh_list[k]
                r_vec = p[id1] - p[id2]
                dist = np.linalg.norm(r_vec)
                
                if dist < 6e20:
                    v_rel = v[id1] - v[id2]
                    frenado = 0.0001 * (6e20 / max(dist, 1e19))**0.5
                    frenado = min(frenado, 0.001)
                    v[id1] -= v_rel * frenado
                    v[id2] += v_rel * frenado
        merged = False
        for j in range(len(bh_list)):
            for k in range(j + 1, len(bh_list)):
                merged_flag, removed_bh = merge_black_holes(bh_list[j], bh_list[k], p, v, m)
                if merged_flag:
                    black_hole_indices.remove(removed_bh)
                    active_bodies.discard(removed_bh)
                    print(f"\nBLACK HOLE MERGER at frame {i}! "
                          f"New mass: {m[bh_list[j]]:.2e} kg - "
                          f"Distance was: {np.linalg.norm(p[bh_list[j]] - p[bh_list[k]]):.2e} m")
                    merged = True
                    break
            if merged:
                break
    
    if hay_estelas:
        for idx in active_bodies:
            trails[idx].append(p[idx].copy())
    
    if SAVE_VIDEO:
        frame = render_frame(p, active_bodies, i, black_hole_indices)
        video_writer.write(frame)
        frame_count += 1
        
        elapsed = time.time() - start_time
        fps_actual = frame_count / elapsed if elapsed > 0 else 0
        eta = (frames - frame_count) / fps_actual if fps_actual > 0 else 0
        
        print(f"Frame {frame_count}/{frames} ({frame_count*100/frames:.1f}%) - "
              f"{fps_actual:.2f} FPS - ETA: {format_time(eta)} - "
              f"Elapsed: {format_time(elapsed)} - {len(active_bodies)} bodies - "
              f"{len(black_hole_indices)} BH       ", end="\r")

##### RUN SIMULATION #####
max_simulation_time = 24 * 3600
try:
    start_wall_time = time.time()
    
    for i in range(frames*1000):
        animate(i)
        if time.time() - start_wall_time > max_simulation_time:
            print(f"\n️ Límite de tiempo de {format_time(max_simulation_time)} alcanzado.")
            break

except KeyboardInterrupt:
    print("\n\n Simulación interrumpida manualmente por el usuario.")

except Exception as e:
    print(f"\n\n ERROR INESPERADO: {e}")

finally:
    ##### CLEANUP #####
    if SAVE_VIDEO:
        video_writer.release()
        
        total_time = time.time() - start_time
        print(f"\n\n✅ Video saved: {filename}")
        print(f"   Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"   Frames: {frame_count}")
        print(f"   Average FPS: {frame_count/total_time:.2f}")
        print(f"   Video duration: {frame_count/FPS:.1f}s")
        print(f"   Final black holes: {len(black_hole_indices)}")
print("\nGalaxy collision complete!")
