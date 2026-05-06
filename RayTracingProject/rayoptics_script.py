# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from rayoptics.environment import *
from rayoptics.optical.opticalmodel import OpticalModel

def create_plano_convex(is_reversed=False, is_blue=False):
    """ Create Plano-Convex Lens """
    opm = OpticalModel()
    sm = opm.seq_model
    osp = opm.optical_spec
    
    # 1. aperture and field
    osp.pupil = PupilSpec(osp, key=['entrance_pupil', 'diameter'], value=30.0)
    osp.field_of_view = FieldSpec(osp, key=['object', 'angle'], flds=[0.0])
    
    # 2. wavelength
    if is_blue:
        osp.spectral_region = WvlSpec([(486.132, 1.0)])
        n_glass = 1.63208
    else:
        osp.spectral_region = WvlSpec([(587.5618, 1.0)])
        n_glass = 1.62004
        
    # 3. Parameters
    EFL_target = 115.0
    thickness = 7.4
    
    r = EFL_target * (1.62004 - 1.0)
    
    # 4. Construct surfaces
    opm.radius_mode = True
    
    sm.gaps[0].thi = 1e10 
    
    if not is_reversed:
        sm.add_surface([r, thickness, 'F2', 'Schott'])
        sm.add_surface([1e18, 115.0])
    else:
        sm.add_surface([1e18, thickness, 'F2', 'Schott'])
        sm.add_surface([-r, 115.0]) 

    opm.update_model()
    
    try:
        bfl = opm.parax_model.first_order_data()[0].bfl
        sm.gaps[-1].thi = bfl
    except:
        pass
    
    opm.update_model()
    return opm

def calc_geo_radius(opm):
    """ calc geo """
    pm = opm.parax_model
    fob = pm.opt_model.parax_model.first_order_data()
    return fob[0].efl, fob[0].bfl

def create_duty4_split_lens():
    """ Duty 4 splitting lens """
    opm = OpticalModel()
    sm = opm.seq_model
    osp = opm.optical_spec
    
    osp.pupil = PupilSpec(osp, key=['entrance_pupil', 'diameter'], value=30.0)
    osp.field_of_view = FieldSpec(osp, key=['object', 'angle'], flds=[0.0])
    osp.spectral_region = WvlSpec([(587.5618, 1.0)])
    
    opm.radius_mode = True
    
    C1 = -0.000438
    C3 = 0.014436
    
    R1 = 1.0 / C1
    R3 = 1.0 / C3
    
    sm.gaps[0].thi = 1e10
    
    # Lens 1
    sm.add_surface([R1, 7.2, 'F2', 'Schott'])
    sm.add_surface([1e18, 1.0])
    
    # Lens 2
    sm.add_surface([R3, 7.2, 'F2', 'Schott'])
    sm.add_surface([1e18, 115.0])
    
    opm.update_model()
    
    try:
        bfl = opm.parax_model.first_order_data()[0].bfl
        sm.gaps[-1].thi = bfl
    except:
        pass
    
    opm.update_model()
    return opm

def save_layout_image(opm, filename, title="Optical Layout"):
    layout_fig = plt.figure(FigureClass=InteractiveLayout, opt_model=opm, do_draw_rays=True)
    layout_fig.suptitle(title, fontsize=12)
    layout_fig.plot()
    layout_fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(layout_fig)
    print(f"[{filename}] Layout plot saved successfully.")

if __name__ == '__main__':
    print("=== RayOptics Model ===")
    
    # Duty 1
    opm1 = create_plano_convex(is_reversed=False, is_blue=False)
    efl1, bfl1 = calc_geo_radius(opm1)
    print(f"Duty 1: EFL={efl1:.3f} mm, BFL={bfl1:.3f} mm")
    
    # Duty 2
    opm2 = create_plano_convex(is_reversed=True, is_blue=False)
    efl2, bfl2 = calc_geo_radius(opm2)
    print(f"Duty 2: EFL={efl2:.3f} mm, BFL={bfl2:.3f} mm")
    
    # Duty 3
    opm3 = create_plano_convex(is_reversed=True, is_blue=True)
    efl3, bfl3 = calc_geo_radius(opm3)
    print(f"Duty 3: EFL={efl3:.3f} mm, BFL={bfl3:.3f} mm")

    # Duty 4 & Optical Layout Graphs
    print("\n--- Generating Duty 4 Layout using RayOptics ---")
    opm4 = create_duty4_split_lens()
    efl4, bfl4 = calc_geo_radius(opm4)
    print(f"Duty 4: EFL={efl4:.3f} mm, BFL={bfl4:.3f} mm")
    
    # Generating Ray Tracing Layouts 
    save_layout_image(opm1, "rayoptics_layout_duty1.png", "Duty 1: Plano-Convex (Forward)")
    save_layout_image(opm2, "rayoptics_layout_duty2.png", "Duty 2 & 3: Plano-Convex (Reversed)")
    save_layout_image(opm4, "rayoptics_layout_duty4.png", "Duty 4: Optimized Spilt Lens System")
    
    print("\nAll tasks completed. Please check the generated .png files.")