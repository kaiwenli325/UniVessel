import re
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.interpolate import splprep, splev
from collections import deque
from collections import deque, defaultdict
import argparse


# ================= Helper: spatial hash grid (speeds up collision detection) =================
class SpatialHash:
    def __init__(self, cell_size=200):
        self.cell_size = cell_size
        self.grid = defaultdict(list) # {(grid_x, grid_y): [segment_data, ...]}
        self.segments = []  # coordinates of all added segments [(p1, p2), ...]

    def _get_cells(self, p1, p2):
        """Return all grid cells a segment overlaps."""
        min_x = min(p1[0], p2[0])
        max_x = max(p1[0], p2[0])
        min_y = min(p1[1], p2[1])
        max_y = max(p1[1], p2[1])

        start_cx = int(min_x // self.cell_size)
        end_cx = int(max_x // self.cell_size)
        start_cy = int(min_y // self.cell_size)
        end_cy = int(max_y // self.cell_size)

        cells = []
        for cx in range(start_cx, end_cx + 1):
            for cy in range(start_cy, end_cy + 1):
                cells.append((cx, cy))
        return cells

    def add_segment(self, p1, p2, segment_idx):
        """Add a segment to the grid."""
        self.segments.append((p1, p2))
        cells = self._get_cells(p1, p2)
        for key in cells:
            self.grid[key].append(segment_idx)

    def check_collision(self, p1, p2, ignore_connected_idx=None):
        """Check whether segment (p1, p2) intersects any segment already in the grid."""
        
        # Fast test: CCW-based segment intersection.
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

        def intersect(A, B, C, D):
            return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

        cells = self._get_cells(p1, p2)
        potential_collisions = set()
        for key in cells:
            for idx in self.grid[key]:
                potential_collisions.add(idx)
        
        for idx in potential_collisions:
            # Ignore the parent connection (touching at a node is not a crossing).
            if idx == ignore_connected_idx:
                continue
                
            other_p1, other_p2 = self.segments[idx]
            
            # Strict intersection test.
            if intersect(p1, p2, other_p1, other_p2):
                return True  # crossing found
        return False
    

class NaturalVesselGenerator:
    def __init__(self, filepath):
        self.filepath = filepath
        self.id_map = {} 
        self.data = {}
        
        self.id_nodes = None
        self.id_conn = None
        self.id_counts = None
        self.id_radii = None
        
        self.nodes = []
        self.raw_connectivity = []
        self.raw_counts = []
        self.raw_radii_data = []
        
        self.node_radii = {} 
        self.directed_edges_map = {} # {parent: [(child, edge_idx), ...]}
        self.valid_segments = [] 
        
        self.final_lines = []
        self.final_widths = []
        self.final_bifs = []

    def parse(self):
        print(f"[-] Reading file: {self.filepath} ...")
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")

        with open(self.filepath, 'r') as f:
            lines = f.readlines()

        header_end = 0
        for i, line in enumerate(lines):
            line = line.strip()
            if line.startswith("# Data section"): 
                header_end = i
                break
            
            match = re.search(r'([A-Za-z]+)\s*\{\s*([A-Za-z0-9\[\]]+)\s+([A-Za-z0-9]+)\s*\}\s*@(\d+)', line)
            if match:
                data_name = match.group(3)
                marker_id = int(match.group(4))
                self.id_map[marker_id] = data_name
                
                if "VertexCoordinates" in data_name: self.id_nodes = marker_id
                elif "EdgeConnectivity" in data_name: self.id_conn = marker_id
                elif "NumEdgePoints" in data_name: self.id_counts = marker_id
                elif "Radii" in data_name: self.id_radii = marker_id

        if None in [self.id_nodes, self.id_conn, self.id_counts, self.id_radii]:
            raise ValueError("Parse failed: required .am data-block definitions not found.")

        current_marker = None
        self.data = {k: [] for k in self.id_map.keys()}
        
        for line in lines[header_end:]:
            line = line.strip()
            if not line or line.startswith('#'): continue
            if line.startswith('@'):
                try: current_marker = int(line[1:])
                except: pass
                continue
            
            if current_marker in self.data:
                parts = line.split()
                try: vals = [float(x) for x in parts]
                except: continue
                
                if current_marker == self.id_nodes:
                    if len(vals)==3: self.data[current_marker].append(vals)
                elif current_marker == self.id_conn:
                    if len(vals)==2: self.data[current_marker].append([int(v) for v in vals])
                else:
                    self.data[current_marker].extend(vals)

        self.nodes = np.array(self.data[self.id_nodes])
        self.raw_connectivity = np.array(self.data[self.id_conn], dtype=int)
        self.raw_counts = np.array(self.data[self.id_counts], dtype=int)
        self.raw_radii_data = np.array(self.data[self.id_radii])
        
        print(f"[-] Raw data: {len(self.nodes)} nodes, {len(self.raw_connectivity)} connections.")

    def orient_network(self):
        """
        Determine the root node and flow direction (root -> leaf).
        The node with the largest radius is the root; a BFS fixes the direction.
        """
        print("[-] Analysing vessel flow direction (root -> leaf)...")
        
        self.node_radii = np.zeros(len(self.nodes))
        radii_offset = 0
        
        adj_undirected = {i: [] for i in range(len(self.nodes))}
        
        for idx, (u, v) in enumerate(self.raw_connectivity):
            count = self.raw_counts[idx]
            if count > 0 and (radii_offset + count) <= len(self.raw_radii_data):
                r_u = self.raw_radii_data[radii_offset]
                r_v = self.raw_radii_data[radii_offset + count - 1]
                if u < len(self.nodes): self.node_radii[u] = max(self.node_radii[u], r_u)
                if v < len(self.nodes): self.node_radii[v] = max(self.node_radii[v], r_v)
            
            radii_offset += count
            if u < len(self.nodes) and v < len(self.nodes):
                adj_undirected[u].append((v, idx))
                adj_undirected[v].append((u, idx))

        visited = np.zeros(len(self.nodes), dtype=bool)
        self.directed_edges_map = {i: [] for i in range(len(self.nodes))}
        self.potential_roots = [] 
        
        while True:
            unvisited = np.where(~visited)[0]
            unvisited_connected = [i for i in unvisited if len(adj_undirected[i]) > 0]
            if not unvisited_connected: break
            
            root = max(unvisited_connected, key=lambda i: self.node_radii[i])
            self.potential_roots.append(root)
            
            queue = deque([root])
            visited[root] = True
            
            while queue:
                curr = queue.popleft()
                for neighbor, edge_idx in adj_undirected[curr]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
                        self.directed_edges_map[curr].append((neighbor, edge_idx))
        
        print(f"[-] Flow analysis done; identified {len(self.potential_roots)} root node(s).")

    def filter_and_generate(self, 
                            center, 
                            radius, 
                            points=50, 
                            tortuosity=0.2, 
                            stiffness=0.25, 
                            len_thresh=0.0, 
                            max_deep_len=1200.0, 
                            show_bif=False, 
                            protect_radius_thresh=5.0, 
                            level=3,
                            rad_scale=0.5,    # overall radius scaling (replaces the former rad_compression)
                            rad_gamma=1.5,    # key: stretches the radius distribution; >1.0 widens thick/thin gap
                            rad_boost = 3,
                            min_wids=10,
                            suppress_radius=2.5,
                            suppress_dist_range=3000.0,
                            avoid_collision_radius=2.5
                            ):
        print(f"[-] Filtering and generating (center: {center}, R: {radius})...")
        
        x_min, x_max = center[0] - radius, center[0] + radius
        y_min, y_max = center[1] - radius, center[1] + radius
        
        def is_in_crop(node_idx):
            p = self.nodes[node_idx]
            return (x_min <= p[0] <= x_max) and (y_min <= p[1] <= y_max)

        self.valid_segments = []
        valid_adj = {i: [] for i in range(len(self.nodes))}

        # Initialise the spatial hash (a cell size around 200 works well).
        spatial_hasher = SpatialHash(cell_size=250)
        
        # Record each parent's segment index so parent-child links are not treated as crossings.
        # queue item: (node_id, level, cum_dist, parent_segment_index)
        # The root has no parent segment index; use -1.
        queue = deque()
        for root in self.potential_roots:
            if is_in_crop(root):
                queue.append((root, 1, 0.0, -1))
        
        traversed_nodes = set([q[0] for q in queue])
        
        while queue:
            parent, current_level, cum_dist, parent_seg_idx = queue.popleft() # Unpack 3 values
            children_info = self.directed_edges_map.get(parent, [])
            
            # Suppress small-vessel branching near the root.
            children_to_process = children_info[:]  # by default process all children
            
            # If this is a branch point (>=2 children) and a small vessel.
            # Use self.node_radii[parent] as the current node's radius estimate.
            is_bifurcation = (len(children_info) >= 2)
            current_rad = self.node_radii[parent]
            
            if is_bifurcation and (current_rad < suppress_radius):
                # Keep probability: the closer to the root, the lower it is.
                # dist=0 -> prob=0.1 (lowest keep rate)
                # dist=3000 -> prob=1.0 (always kept)
                prob_keep = np.clip(cum_dist / suppress_dist_range, 0.0, 0.85)
                
                # Roll the dice.
                if np.random.rand() > prob_keep:
                    # Suppress: keep only the thickest child vessel.
                    best_child = None
                    max_r = -1.0
                    
                    for child, edge_idx in children_info:
                        # Peek at each child vessel's starting radius.
                        offset = sum(self.raw_counts[:edge_idx])
                        count = self.raw_counts[edge_idx]
                        r_val = self.raw_radii_data[offset] if count > 0 else 0
                        
                        if r_val > max_r:
                            max_r = r_val
                            best_child = (child, edge_idx)
                    
                    if best_child:
                        children_to_process = [best_child]

            # Advance to the next level (unless suppressed to a single child).
            if len(children_to_process) >= 2: next_level = current_level + 1
            else: next_level = current_level
            
            for child, edge_idx in children_to_process:
                offset = sum(self.raw_counts[:edge_idx])
                count = self.raw_counts[edge_idx]
                if count > 0:
                    r_data = self.raw_radii_data[offset : offset + count]
                    r_start, r_end = r_data[0], r_data[-1]
                else:
                    r_start, r_end = 1.0, 1.0
                
                u_raw, _ = self.raw_connectivity[edge_idx]
                if u_raw != parent: r_start, r_end = r_end, r_start

                p_pos = self.nodes[parent]
                c_pos_orig = self.nodes[child]
                vec = c_pos_orig - p_pos
                dist_orig = np.linalg.norm(vec)
                
                c_pos_final = c_pos_orig
                dist_final = dist_orig
                is_truncated = False
                
                is_thick_vessel = (r_start > protect_radius_thresh)
                
                if current_level >= level and dist_orig > max_deep_len and not is_thick_vessel:
                    if dist_orig > 1e-6:
                        direction = vec / dist_orig
                        c_pos_final = p_pos + direction * max_deep_len
                        dist_final = max_deep_len
                        is_truncated = True

                # Collision detection.
                is_collision = False
                
                # Only check collisions for small vessels of valid length.
                # Large vessels form the skeleton and should not be pruned by collisions.
                if (r_start < avoid_collision_radius) and (dist_final > 1e-6):
                    # Check whether p_pos -> c_pos_final crosses the existing network.
                    if spatial_hasher.check_collision(p_pos, c_pos_final, ignore_connected_idx=parent_seg_idx):
                        is_collision = True
                        # print(f"DEBUG: Pruned crossing vessel at level {current_level}")
                
                # On collision, skip (prune) this vessel segment.
                if is_collision:
                    continue 

                # Add to the valid list.
                current_seg_idx = len(self.valid_segments)  # index of the newly added segment
                
                self.valid_segments.append({
                    'p_id': parent, 'c_id': child,
                    'p_pos': p_pos, 'c_pos': c_pos_final,
                    'r_start': r_start, 'r_end': r_end,
                    'dist': dist_final
                })
                valid_adj[parent].append(child)
                valid_adj[child].append(parent)

                # Register in the spatial hash.
                spatial_hasher.add_segment(p_pos, c_pos_final, current_seg_idx)

                if is_in_crop(child) and not is_truncated:
                    if child not in traversed_nodes:
                        traversed_nodes.add(child)
                        # Update cumulative distance and enqueue.
                        queue.append((child, next_level, cum_dist + dist_final, current_seg_idx))

        print(f"[-] {len(self.valid_segments)} valid vessel segment(s) remain after filtering.")

        # Inner helper: tangent computation.
        def get_tangent_internal(curr_id, target_id, curr_pos_override=None, target_pos_override=None):
            neighbors = valid_adj.get(curr_id, [])
            curr_pos = curr_pos_override if curr_pos_override is not None else self.nodes[curr_id]
            target_pos = target_pos_override if target_pos_override is not None else self.nodes[target_id]
            
            default = target_pos - curr_pos
            norm = np.linalg.norm(default)
            if norm > 1e-6: default /= norm
            else: return np.zeros(3)

            if len(neighbors) == 2:
                n1, n2 = neighbors[0], neighbors[1]
                vec = self.nodes[n2] - self.nodes[n1]
                nm = np.linalg.norm(vec)
                if nm > 1e-6:
                    tan = vec / nm
                    if np.dot(tan, default) < 0: tan = -tan
                    return tan
            return default

        self.final_lines = []
        self.final_widths = []
        
        out_degree_map = {}
        for seg in self.valid_segments:
            p = seg['p_id']
            out_degree_map[p] = out_degree_map.get(p, 0) + 1

        filtered_count = 0
        for seg in self.valid_segments:
            p_id, c_id = seg['p_id'], seg['c_id']
            p_pos, c_pos = seg['p_pos'], seg['c_pos']
            
            is_leaf = (out_degree_map.get(c_id, 0) == 0)
            
            if is_leaf and seg['dist'] < len_thresh:
                filtered_count += 1
                continue

            seg_len = seg['dist']
            if seg_len < 1e-6: continue

            tan_s = get_tangent_internal(p_id, c_id, curr_pos_override=p_pos, target_pos_override=c_pos)
            tan_e = get_tangent_internal(c_id, p_id, curr_pos_override=c_pos, target_pos_override=p_pos)

            pts = [p_pos]
            pts.append(p_pos + tan_s * (seg_len * stiffness))
            
            for i in range(2):
                t = 0.35 + i * 0.3
                base = p_pos + (c_pos - p_pos) * t
                jit = (np.random.rand(3) - 0.5) * 2; jit[2] *= 0.1
                nm = np.linalg.norm(jit)
                if nm > 0: pts.append(base + (jit/nm) * (seg_len * tortuosity))
            
            pts.append(c_pos + tan_e * (seg_len * stiffness))
            pts.append(c_pos)

            try:
                tck, u = splprep(np.array(pts).T, k=3, s=0)
                curve = np.array(splev(np.linspace(0, 1, points), tck)).T
            except:
                curve = np.linspace(p_pos, c_pos, points)

            pts_2d = curve[:, 0:2]
            segs = np.array([pts_2d[:-1], pts_2d[1:]]).transpose(1, 0, 2)
            rads = np.linspace(seg['r_start'], seg['r_end'], points)
            wids = (rads[:-1] + rads[1:]) * 0.5
            
            wids = np.power(wids, rad_gamma) * rad_scale + rad_boost   
            # wids = np.where(wids < 20, wids + 20, wids)
            wids = np.maximum(wids, min_wids)  
            
            self.final_lines.append(segs)
            self.final_widths.append(wids)

        self.final_bifs = []
        if True: 
            conn_count = {}
            for seg in self.valid_segments:
                u, v = seg['p_id'], seg['c_id']
                conn_count[u] = conn_count.get(u, 0) + 1
                conn_count[v] = conn_count.get(v, 0) + 1
            
            for nid, cnt in conn_count.items():
                if cnt >= 3:
                    self.final_bifs.append(self.nodes[nid])
            self.final_bifs = np.array(self.final_bifs)
        
        print(f"[-] Generation done (short vessels filtered: {filtered_count}).")

    def plot(self, save_path, center, radius, scale_rad=0.5, rad_thresh=0.0, show_bif=True, bif_size=15, dpi=300):
        if not self.final_lines:
            print("Warning: no image data.")
            return

        all_segs = np.concatenate(self.final_lines)
        all_wids = np.concatenate(self.final_widths)
        
        if rad_thresh > 0:
            mask = all_wids >= rad_thresh
            all_segs = all_segs[mask]
            all_wids = all_wids[mask]

        # Use add_axes([0, 0, 1, 1]) to fill the canvas with no margin,
        # so the image size is exactly figsize * dpi.
        fig = plt.figure(figsize=(12, 12), facecolor='black')
        ax = fig.add_axes([0, 0, 1, 1], facecolor='black')
        
        lc = LineCollection(all_segs, linewidths=all_wids * scale_rad, colors='white', capstyle='round')
        ax.add_collection(lc)
        
        if show_bif and len(self.final_bifs) > 0:
            # Here s is the marker size (points^2); without scaling it may look different across resolutions,
            # but the (x, y) positions are exact data coordinates.
            ax.scatter(self.final_bifs[:,0], self.final_bifs[:,1], s=bif_size, c='red', zorder=10, edgecolors='none')

        # Field of view (data coordinates).
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        
        ax.set_aspect('equal')
        ax.axis('off')
        
        # Save directly without bbox_inches='tight'.
        # The resulting image is exactly 12*300 = 3600x3600.
        plt.savefig(save_path, dpi=dpi, facecolor='black')
        plt.close()
        print(f"[-] Saved: {save_path}")

    def save_bifurcation_nodes(self, output_txt_path, center, radius, img_size_px=3600):
        """
        Save bifurcation coordinates, converted to pixel coordinates.
        
        Args:
            img_size_px (int): output image side length in pixels (figsize * dpi),
                               e.g. figsize=12, dpi=300 -> 3600.
        """
        print(f"[-] Extracting bifurcation coordinates (to {img_size_px}x{img_size_px} pixels)...")
        
        if len(self.final_bifs) == 0:
            with open(output_txt_path, 'w') as f: pass
            return

        # Define the physical bounds.
        x_min = center[0] - radius
        # y_max is the physical Y at the top of the image (assuming Y points up).
        y_max = center[1] + radius 
        
        # Scale factor (pixels per micron).
        # Physical width = radius * 2.
        physical_width = radius * 2
        scale_factor = img_size_px / physical_width

        try:
            with open(output_txt_path, 'w') as f:
                for point in self.final_bifs:
                    raw_x, raw_y = point[0], point[1]
                    
                    # --- coordinate conversion ---
                    # Relative physical coordinates.
                    rel_x = raw_x - x_min
                    rel_y = y_max - raw_y  # downward is positive
                    
                    # Scale to pixel coordinates (key step).
                    pixel_col = rel_x * scale_factor
                    pixel_row = rel_y * scale_factor
                    
                    # Bounds check.
                    if 0 <= pixel_col <= img_size_px and 0 <= pixel_row <= img_size_px:
                        f.write(f"{pixel_col:.4f} {pixel_row:.4f}\n")
            
            print(f"[-] Bifurcations saved: {output_txt_path}")
        except Exception as e:
            print(f"Error: failed to write TXT - {e}")

# ================== Main ==================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Render a simulated vessel graph (.am) into a mask and bifurcation coordinates.')
    parser.add_argument('--filepath', type=str, required=True,
                        help='Input vessel graph (.am) produced by main.py.')
    parser.add_argument('--output_png', type=str, required=True,
                        help='Output vessel-mask image.')
    parser.add_argument('--output_txt_path', type=str, required=True,
                        help='Output bifurcation coordinate file.')
    args = parser.parse_args()
        
    filename = args.filepath 
    output_png = args.output_png
    
    import os
    if not os.path.exists(filename):
        print(f"{filename} not found; trying retina_cco.txt...")
        filename = "retina_cco.txt"

    gen = NaturalVesselGenerator(filename)
    gen.parse()
    gen.orient_network()
    
    CROP_CENTER = (2400+np.random.normal(0.,100.), 0)
    CROP_RADIUS = 7000 
    
    gen.filter_and_generate(
        center=CROP_CENTER, 
        radius=CROP_RADIUS,
        points=60, 
        tortuosity=0.04, 
        stiffness=0.1,
        len_thresh=500,  # drop fragmented vessels shorter than this length
        show_bif=False,

        # Limit small-vessel length.
        max_deep_len=3600.0, 
        protect_radius_thresh=16,  # vessels thicker than this radius are not length-limited
        level=4,  # ≥
        
        # Radius scaling.
        rad_scale=4.0,    # overall radius scaling (replaces the former rad_compression)
        rad_gamma=0.72,    # key: stretches the radius distribution; >1.0 widens thick/thin gap
        rad_boost=10,
        min_wids=0,

        # Limit small-vessel branching near the optic disc.
        suppress_radius=30.0,       # vessels with radius below this are treated as small
        suppress_dist_range=7000.0, # within this distance of the root, branches are dropped probabilistically

        avoid_collision_radius=0.0  # vessels thinner than this radius undergo collision avoidance
    )
    
    gen.plot(
        save_path=output_png,
        center=CROP_CENTER,
        radius=CROP_RADIUS,
        scale_rad=0.14+np.random.normal(0., 0.005),
        show_bif=False,
        bif_size=11
    )

    gen.save_bifurcation_nodes(
        args.output_txt_path,
        center=CROP_CENTER, 
        radius=CROP_RADIUS)