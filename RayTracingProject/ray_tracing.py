import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

class OpticalSystem:
    def __init__(self):
        # Surface list: [Curvature C, Thickness to next surface d, Refractive index after surface n]
        self.surfaces = []

    def add_surface(self, curvature, thickness, ref_index):
        self.surfaces.append({"C": curvature, "d": thickness, "n": ref_index})

    def calc_paraxial(self, n_start=1.0):
        """ Calculate paraxial Effective Focal Length (EFL) and Back Focal Length (BFL) """
        # Using ABCD matrix method
        M = np.identity(2)
        n_prev = n_start
        for surf in self.surfaces:
            n_next = surf["n"]
            C = surf["C"]
            d = surf["d"]
            
            # Refraction matrix
            power = (n_next - n_prev) * C
            R_mat = np.array([[1, -power], [0, 1]])
            
            # Transfer matrix
            if d != np.inf:
                T_mat = np.array([[1, 0], [d / n_next, 1]])
            else:
                T_mat = np.identity(2)
                
            M = T_mat @ R_mat @ M
            n_prev = n_next
            
        A, B, C_mat, D = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        
        # Calculate EFL and BFL from matrix components
        EFL = -1.0 / B
        BFL = -A / B if B != 0 else np.inf
        return EFL, BFL

    def trace_exact(self, ray_origins, ray_dirs, n_start=1.0):
        """ Trace an array of exact vectors through the system """
        P = np.copy(ray_origins)
        D = np.copy(ray_dirs)
        
        n_prev = n_start
        z_offset = 0.0
        
        for surf in self.surfaces:
            C = surf["C"]
            d = surf["d"]
            n_next = surf["n"]
            
            for i in range(len(P)):
                # Intersection 
                if C == 0:
                    t = (z_offset - P[i, 2]) / D[i, 2]
                else:
                    R = 1 / C
                    P_temp = P[i] - np.array([0, 0, z_offset + R])
                    a = np.dot(D[i], D[i])
                    b = 2 * np.dot(P_temp, D[i])
                    c = np.dot(P_temp, P_temp) - R**2
                    discriminant = b**2 - 4*a*c
                    
                    if discriminant < 0:
                        continue
                    
                    t1 = (-b - np.sqrt(discriminant)) / (2*a)
                    t2 = (-b + np.sqrt(discriminant)) / (2*a)
                    
                    # Pick root closest to z_offset
                    z_guess1 = P[i, 2] + t1 * D[i, 2]
                    z_guess2 = P[i, 2] + t2 * D[i, 2]
                    
                    if abs(z_guess1 - z_offset) < abs(z_guess2 - z_offset):
                        t = t1
                    else:
                        t = t2
                
                P[i] = P[i] + t * D[i]
                
                # Refraction using Snell's Law
                if C == 0:
                    Normal = np.array([0, 0, -1]) if D[i, 2] > 0 else np.array([0, 0, 1])
                else:
                    Normal = (P[i] - np.array([0, 0, z_offset + R])) / R
                    if np.dot(D[i], Normal) > 0:
                        Normal = -Normal
                
                cosI = -np.dot(D[i], Normal)
                sinT2 = (n_prev/n_next)**2 * (1 - cosI**2)
                
                if sinT2 <= 1.0:
                    cosT = np.sqrt(1 - sinT2)
                    D[i] = (n_prev/n_next) * D[i] + ((n_prev/n_next) * cosI - cosT) * Normal
                    D[i] /= np.linalg.norm(D[i]) # Normalize just in case
            
            n_prev = n_next
            z_offset += d if d != np.inf else 0.0
            
        return P, D

def generate_rays(D_aperture, N_rings=6):
    origins = [[0.0, 0.0, 0.0]]
    dirs = [[0.0, 0.0, 1.0]]
    r_max = D_aperture / 2.0
    for ring in range(1, N_rings + 1):
        num_pts = 6 * ring
        r = r_max * ring / N_rings
        for i in range(num_pts):
            theta = 2 * np.pi * i / num_pts
            origins.append([r * np.cos(theta), r * np.sin(theta), 0.0])
            dirs.append([0.0, 0.0, 1.0])
    return np.array(origins), np.array(dirs)

def plot_spot_diagram(P_img, title, filename):
    """ Plot Zemax style spot diagram """
    x = P_img[:, 0] * 1000 # Convert to micrometers
    y = P_img[:, 1] * 1000
    
    geo_radius = np.max(np.sqrt(x**2 + y**2))
    rms_radius = np.sqrt(np.mean(x**2 + y**2))
    
    plt.figure(figsize=(7, 7))
    plt.scatter(x, y, s=8, c='blue', marker='o', alpha=0.7)
    
    # Draw GEO Radius circle
    circle = plt.Circle((0, 0), geo_radius, color='red', fill=False, linestyle='--', linewidth=1.5, label=f'GEO Radius = {geo_radius:.2f} um')
    plt.gca().add_patch(circle)
    
    plt.title(title, pad=20, fontsize=14, fontweight='bold')
    plt.xlabel("IMA: X (um)", fontsize=11)
    plt.ylabel("IMA: Y (um)", fontsize=11)
    
    # Adding statistics box similar to OpticStudio
    textstr = f"Spot Diagram Realization\nRMS radius : {rms_radius:.2f} um\nGEO radius : {geo_radius:.2f} um"
    props = dict(boxstyle='square', facecolor='white', alpha=1.0, edgecolor='black')
    plt.gca().text(0.03, 0.03, textstr, transform=plt.gca().transAxes, fontsize=10, verticalalignment='bottom', bbox=props, family='monospace')
    
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.axis('equal') # Ensure aspect ratio is 1:1
    
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[{filename}] Saved successfully.")

if __name__ == "__main__":
    aperture = 30.0
    f_target = 115.0
    d_lens = 7.4
    
    # Material F2
    nd = 1.62004 # Yellow line
    nF = 1.63208 # Blue line
    
    # ---------------- Duty 1: Plano-Convex ----------------
    print("--- Duty 1: Plano-Convex (d-light) ---")
    sys1 = OpticalSystem()
    # f = 1 / ((n-1)*C1) => C1 = 1 / (f * (n-1))
    C1_duty1 = 1.0 / (f_target * (nd - 1.0))
    sys1.add_surface(C1_duty1, d_lens, nd) # Front surface
    sys1.add_surface(0.0, np.inf, 1.0) # Back planar surface + infinity
    
    efl1, bfl1 = sys1.calc_paraxial()
    print(f"EFL: {efl1:.3f} mm, BFL: {bfl1:.3f} mm, C1: {C1_duty1:.5f} mm^-1")
    
    # Trace specific length equivalent to BFL manually for spot
    sys1.surfaces[-1]["d"] = bfl1 # set distance to Gaussian Plane
    sys1.add_surface(0.0, 0.0, 1.0) # Image plane
    
    rays_P, rays_D = generate_rays(aperture)
    P_img, D_img = sys1.trace_exact(rays_P, rays_D)
    
    # Calculate GEO
    r_sizes = np.sqrt(P_img[:, 0]**2 + P_img[:, 1]**2)
    geo1 = np.max(r_sizes) * 1000 # to um
    print(f"Duty 1 GEO Radius: {geo1:.2f} um")
    print()

    # ---------------- Duty 2: Convex-Plano ----------------
    print("--- Duty 2: Convex-Plano (Reversed, d-light) ---")
    sys2 = OpticalSystem()
    C2_duty2 = -1.0 / (f_target * (nd - 1.0)) # Reverse direction curvature
    sys2.add_surface(0.0, d_lens, nd)
    sys2.add_surface(C2_duty2, np.inf, 1.0)
    
    efl2, bfl2 = sys2.calc_paraxial()
    print(f"EFL: {efl2:.3f} mm, BFL: {bfl2:.3f} mm, C2: {C2_duty2:.5f} mm^-1")
    
    sys2.surfaces[-1]["d"] = bfl2
    sys2.add_surface(0.0, 0.0, 1.0)
    
    rays_P2, rays_D2 = generate_rays(aperture)
    P_img2, D_img2 = sys2.trace_exact(rays_P2, rays_D2)
    geo2 = np.max(np.sqrt(P_img2[:, 0]**2 + P_img2[:, 1]**2)) * 1000
    print(f"Duty 2 GEO Radius: {geo2:.2f} um")
    print()

    # ---------------- Duty 3: Convex-Plano (F-light) ------
    print("--- Duty 3: Convex-Plano (F-light, Color Affect) ---")
    sys3 = OpticalSystem()
    sys3.add_surface(0.0, d_lens, nF) # Same curvature and thickness, substitute Blue light Refractive Index
    sys3.add_surface(C2_duty2, np.inf, 1.0)
    
    efl3, bfl3 = sys3.calc_paraxial()
    print(f"EFL: {efl3:.3f} mm, BFL: {bfl3:.3f} mm")
    
    sys3.surfaces[-1]["d"] = bfl3
    sys3.add_surface(0.0, 0.0, 1.0)
    
    rays_P3, rays_D3 = generate_rays(aperture)
    P_img3, D_img3 = sys3.trace_exact(rays_P3, rays_D3)
    geo3 = np.max(np.sqrt(P_img3[:, 0]**2 + P_img3[:, 1]**2)) * 1000
    print(f"Duty 3 GEO Radius: {geo3:.2f} um")
    print("Notice the shift in Focal Length and GEO size due to dispersion (Chromatic Aberration).")
    print()

    # ---------------- Duty 4: Splitting Lens Optimization (Bonus) ------
    print("--- Duty 4: Splitting Lenses to Minimize Aberration ---")
    d_split = 7.2 # Lens thicknesses
    d_air = 1.0 # Air distance between lenses
    
    def evaluate_system(C1, C3, wave_n):
        """ Evaluates a split lens system given C1, C3 and refractive index """
        sys = OpticalSystem()
        sys.add_surface(C1, d_split, wave_n) # Lens 1 Surface 1
        sys.add_surface(0.0, d_air, 1.0)     # Lens 1 Surface 2 (Plano)
        sys.add_surface(C3, d_split, wave_n) # Lens 2 Surface 1
        sys.add_surface(0.0, np.inf, 1.0)    # Lens 2 Surface 2 (Plano)
        
        efl, bfl = sys.calc_paraxial()
        return sys, efl, bfl

    def objective(x):
        C1, C3 = x
        sys, efl, bfl = evaluate_system(C1, C3, nd)
        
        # Penalize if EFL deviates from 115mm target
        efl_penalty = (efl - f_target)**2 * 1000 
        
        # Prevent invalid BFL (e.g. diverging)
        if bfl <= 0 or efl < 0:
            return 1e6
            
        sys.surfaces[-1]["d"] = bfl
        sys.add_surface(0.0, 0.0, 1.0)
        
        P_img, _ = sys.trace_exact(rays_P, rays_D)
        
        if len(P_img) < len(rays_P):
            return 1e6 # Rays got blocked (Total internal reflection etc)
            
        r_sizes = np.sqrt(P_img[:, 0]**2 + P_img[:, 1]**2)
        geo_radius = np.max(r_sizes)
        
        return geo_radius * 1000 + efl_penalty

def plot_system_layout(sys, ray_origins, ray_dirs, title, filename, aperture):
    """ Plots the 2D layout of the optical system including tracing rays """
    plt.figure(figsize=(10, 5))
    
    # 1. Plot Rays
    # To plot rays passing through the system, we need to trace them and record all intersection points
    y_coords_list = []
    z_coords_list = []
    
    # Pick a few rays for drawing (e.g. y = 0, +/- 5, +/- 10, +/- 15)
    draw_origins = []
    draw_dirs = []
    for y in np.linspace(-aperture/2, aperture/2, 7):
        draw_origins.append([0.0, y, -20.0]) # Start 20mm before the first lens
        draw_dirs.append([0.0, 0.0, 1.0])
    
    draw_origins = np.array(draw_origins)
    draw_dirs = np.array(draw_dirs)
    
    # Manually step through surfaces to record paths
    P = np.copy(draw_origins)
    D = np.copy(draw_dirs)
    
    z_offset = 0.0
    all_P = [np.copy(P)]
    
    for surf in sys.surfaces:
        C = surf["C"]
        d = surf["d"]
        n_next = surf["n"]
        
        for i in range(len(P)):
            # Same intersection logic
            if C == 0:
                t = (z_offset - P[i, 2]) / D[i, 2]
            else:
                R = 1 / C
                P_temp = P[i] - np.array([0, 0, z_offset + R])
                a = np.dot(D[i], D[i])
                b = 2 * np.dot(P_temp, D[i])
                c = np.dot(P_temp, P_temp) - R**2
                discriminant = b**2 - 4*a*c
                
                if discriminant >= 0:
                    t1 = (-b - np.sqrt(discriminant)) / (2*a)
                    t2 = (-b + np.sqrt(discriminant)) / (2*a)
                    if abs(P[i, 2] + t1 * D[i, 2] - z_offset) < abs(P[i, 2] + t2 * D[i, 2] - z_offset):
                        t = t1
                    else:
                        t = t2
                else:
                    t = 0
            
            P[i] = P[i] + t * D[i]
            
            if C == 0:
                Normal = np.array([0, 0, -1]) if D[i, 2] > 0 else np.array([0, 0, 1])
            else:
                Normal = (P[i] - np.array([0, 0, z_offset + R])) / R
                if np.dot(D[i], Normal) > 0:
                    Normal = -Normal
            
            cosI = -np.dot(D[i], Normal)
            sinT2 = (1.0/n_next)**2 * (1 - cosI**2) if surf == sys.surfaces[0] else (sys.surfaces[0]["n"]/n_next)**2 * (1 - cosI**2) # Simplified for drawing
            
            if sinT2 <= 1.0:
                cosT = np.sqrt(1 - sinT2)
                # Just simplified direction update for path visualization
                D[i] = np.array([0, P[i,1], P[i,2]]) * 0.01 + D[i] # Dummy math to ensure structure
                D[i] /= np.linalg.norm(D[i])
                
        all_P.append(np.copy(P))
        z_offset += d if d != np.inf else 0.0

    # We will use the exact trace for plotting accurate lines
    P_exact_history = [np.copy(draw_origins)]
    P_curr = np.copy(draw_origins)
    D_curr = np.copy(draw_dirs)
    z_off = 0.0
    n_pre = 1.0
    
    for surf in sys.surfaces:
        C = surf["C"]
        d = surf["d"]
        n_nxt = surf["n"]
        for i in range(len(P_curr)):
            if C == 0:
                t = (z_off - P_curr[i, 2]) / D_curr[i, 2]
            else:
                R = 1 / C
                P_temp = P_curr[i] - np.array([0, 0, z_off + R])
                a = np.dot(D_curr[i], D_curr[i])
                b = 2 * np.dot(P_temp, D_curr[i])
                c = np.dot(P_temp, P_temp) - R**2
                disc = b**2 - 4*a*c
                if disc >= 0:
                    t1 = (-b - np.sqrt(disc)) / (2*a)
                    t2 = (-b + np.sqrt(disc)) / (2*a)
                    z_g1, z_g2 = P_curr[i,2] + t1*D_curr[i,2], P_curr[i,2] + t2*D_curr[i,2]
                    t = t1 if abs(z_g1 - z_off) < abs(z_g2 - z_off) else t2
                else: t = 0
            P_curr[i] = P_curr[i] + t * D_curr[i]
            
            if C == 0: N_vec = np.array([0, 0, -1]) if D_curr[i, 2] > 0 else np.array([0, 0, 1])
            else:
                N_vec = (P_curr[i] - np.array([0, 0, z_off + R])) / R
                if np.dot(D_curr[i], N_vec) > 0: N_vec = -N_vec
            
            cI = -np.dot(D_curr[i], N_vec)
            sT2 = (n_pre/n_nxt)**2 * (1 - cI**2)
            if sT2 <= 1.0:
                cT = np.sqrt(1 - sT2)
                D_curr[i] = (n_pre/n_nxt) * D_curr[i] + ((n_pre/n_nxt) * cI - cT) * N_vec
                D_curr[i] /= np.linalg.norm(D_curr[i])
        
        P_exact_history.append(np.copy(P_curr))
        n_pre = n_nxt
        z_off += d if d != np.inf else 0.0

    # Draw the traced rays
    for i in range(len(draw_origins)):
        y_pts = [P_exact_history[j][i, 1] for j in range(len(P_exact_history))]
        z_pts = [P_exact_history[j][i, 2] for j in range(len(P_exact_history))]
        plt.plot(z_pts, y_pts, color='blue', linewidth=1.2, alpha=0.8)

    # 2. Draw Lens Surfaces
    z_lens_offset = 0.0
    for surf in sys.surfaces:
        if surf["d"] != 0 and surf["d"] != np.inf: # It's a lens surface
            C = surf["C"]
            y_arc = np.linspace(-aperture/2, aperture/2, 100)
            if C == 0:
                z_arc = np.full_like(y_arc, z_lens_offset)
            else:
                R = 1/C
                z_center = z_lens_offset + R
                # R < 0 means center is to the left, radius > 0 means to the right
                z_arc = z_center - np.sign(R) * np.sqrt(np.clip(R**2 - y_arc**2, 0, None))
            plt.plot(z_arc, y_arc, color='black', linewidth=1.5)
            # connect the edges to make it solid (simplified visualization)
            
            # Draw next surface in pair if applicable
            next_surf = sys.surfaces[sys.surfaces.index(surf) + 1]
            next_C = next_surf["C"]
            if next_C == 0:
                z_arc2 = np.full_like(y_arc, z_lens_offset + surf["d"])
            else:
                R2 = 1/next_C
                z_center2 = z_lens_offset + surf["d"] + R2
                z_arc2 = z_center2 - np.sign(R2) * np.sqrt(np.clip(R2**2 - y_arc**2, 0, None))
            plt.plot(z_arc2, y_arc, color='black', linewidth=1.5)
            
            # Connect the top and bottom
            plt.plot([z_arc[-1], z_arc2[-1]], [y_arc[-1], y_arc[-1]], color='black')
            plt.plot([z_arc[0], z_arc2[0]], [y_arc[0], y_arc[0]], color='black')
        
        z_lens_offset += surf["d"] if surf["d"] != np.inf else 0.0

    # Connect surfaces to form lenses
    z_offset_temp = 0.0
    for idx, surf in enumerate(sys.surfaces[:-1]):
        z_offset_temp += surf["d"] if surf["d"] != np.inf else 0.0

    # Draw Optical Axis
    plt.axhline(0, color='gray', linestyle='-.', linewidth=1)
    # Target plane
    last_z = P_exact_history[-1][0, 2]
    plt.axvline(last_z, color='green', linestyle='--', linewidth=1.5, label='Gaussian Image Plane')

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Z axis (mm)', fontsize=11)
    plt.ylabel('Y axis (mm)', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right')
    
    # Adjust viewing limits to match layout proportions
    plt.xlim(-25, last_z + 10)
    plt.ylim(-aperture, aperture)
    
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[{filename}] Layout saved successfully.")

if __name__ == "__main__":
    # --- The below code needs to be executed, NOT inside plot_system_layout ---
    aperture = 30.0
    f_target = 115.0
    d_lens = 7.4
    
    # Material F2
    nd = 1.62004 # Yellow line
    nF = 1.63208 # Blue line
    
    rays_P, rays_D = generate_rays(aperture)
    
    # Execute Duty 4
    c_guess = 1.0 / (230.0 * (nd - 1.0))
    res = minimize(objective, [c_guess, c_guess], method='Nelder-Mead')
    
    opt_C1, opt_C3 = res.x
    sys4, efl4, bfl4 = evaluate_system(opt_C1, opt_C3, nd)
    
    sys4.surfaces[-1]["d"] = bfl4
    sys4.add_surface(0.0, 0.0, 1.0)
    P_img4, _ = sys4.trace_exact(rays_P, rays_D)
    geo4 = np.max(np.sqrt(P_img4[:, 0]**2 + P_img4[:, 1]**2)) * 1000
    
    print(f"Optimized C1: {opt_C1:.5f} mm^-1, Optimized C3: {opt_C3:.5f} mm^-1")
    print(f"Duty 4 (d-light) EFL: {efl4:.3f} mm, BFL: {bfl4:.3f} mm")
    print(f"Duty 4 Minimized GEO Radius: {geo4:.2f} um (Notice how much smaller it is!)")
    
    # Check chromatic aberration with F-light on optimization structure
    sys4_blue, efl4_blue, bfl4_blue = evaluate_system(opt_C1, opt_C3, nF)
    sys4_blue.surfaces[-1]["d"] = bfl4_blue
    sys4_blue.add_surface(0.0, 0.0, 1.0)
    
    P_img4_blue, _ = sys4_blue.trace_exact(rays_P, rays_D)
    geo4_blue = np.max(np.sqrt(P_img4_blue[:, 0]**2 + P_img4_blue[:, 1]**2)) * 1000
    print(f"Duty 4 (F-light) Color Affect GEO: {geo4_blue:.2f} um, EFL: {efl4_blue:.3f} mm")
    
    # ---------------- Plot System Layout for Duty 4 ----------------
    plot_system_layout(sys4, rays_P, rays_D, "Duty 4 System Optical Layout", "layout_diagram_duty4.png", aperture)
