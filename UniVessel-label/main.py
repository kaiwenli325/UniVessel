import argparse

from pymira import spatialgraph, reanimate, combine_graphs, amirajson
from pymira.spatialgraph import update_array_index,delete_vertices,GVars
from pymira.csv2amira import csv2amira
import pathlib
import pandas as pd

import os
from os.path import join
import shutil
import numpy as np
from numpy import asarray as arr
from tqdm import trange, tqdm

from retinasim.capillary_bed import direct_arterial_venous_connection, voronoi_capillary_bed, remove_arteriole  
from retinasim.utility import join_feeding_vessels, make_dir, remove_endpoint_nodes, remove_all_endpoints, identify_inlet_outlet, reanimate_sim, filter_graph_by_radius, make_dir, create_directories
from retinasim.eye import Eye
from retinasim import lsystem, inject, vascular, sine_interpolate
from retinasim.scripts.create_enface import create_enface
from retinasim.scripts.create_surface import create_surface
from retinasim.scripts.project_graph_to_surface import project_to_surface
from retinasim.embed import embed
from retinasim.vascular import run_sim         
    
def generate_lsystem(opath=None,lpath=None,gfile=None,screen_grab=False,eye=None):

    """
    Create L-system seed networks (arterial and venous, with upper and lower retina segments created separately)
    """

    lsystem.simulate_cco_seed(prefix='',params=None,max_cycles=5,path=lpath,plot=False,dataPath=opath,eye=eye)  # generate the initial arterial/venous seed vessels
    mfiles = ['retina_artery_lower.am','retina_vein_lower.am','retina_artery_upper.am','retina_vein_upper.am']
    
    # Combine the four basic L-system vessel graphs into one.
    # combined_graph is essentially an Amira-mesh object holding edges and vertices.
    combined_graph = combine_graphs.combine_cco(opath,[join(lpath,m) for m in mfiles],gfile) 
    
    # Screen grab result
    if screen_grab:
        domain_radius = (eye.domain[0,1]-eye.domain[0,0])/2.
        # Plot with pymira.tubeplot.
        vis = combined_graph.plot_graph(show=False,block=False,domain_radius=domain_radius*2.2,bgcolor=[1.,1.,1.])
        vis.add_torus(centre=eye.optic_disc_centre,torus_radius=eye.optic_disc_radius,tube_radius=20.,color=[0.,0.,0.]) # radial_resolution=30, tubular_resolution=20
        vis.add_torus(centre=eye.fovea_centre,torus_radius=eye.fovea_radius,tube_radius=20.,color=[0.,0.,0.])
        vis.add_torus(centre=eye.macula_centre,torus_radius=eye.macula_radius,tube_radius=20.,color=[0.,0.,0.])
        
        centre = eye.occular_centre.copy()
        centre[2] = 0.
        vis.add_torus(centre=centre,torus_radius=domain_radius,tube_radius=20.,color=[0.,0.,0.])
        fname = join(opath,"lsystem.png")
        vis.screen_grab(fname)
        vis.destroy_window()
        print(f'L-system grab file: {fname}')
        
    return combined_graph, mfiles
    
def vascular_config(Actions="coarse;macula;resolve",FrozenFactor=0,eye=None,cfile=None, \
                    ArteryInPath=None,VeinInPath=None,ArteryOutPath=None,VeinOutPath=None,macula_fraction=1.,FlowFactor=2.,quad='upper',Frozen=None,
                    MinTerminalLength=0,TargetStep=0,set_quad=True,regulate_filepaths=False):

    """
    Run vascular on upper and lower sections separately
    The output path (opath) the cco directory by default
    """

    # Edit config files
    # if cfile is None:
    #     cfile = join(opath,'retina_artery_discs_params.json')
    vcfg = vascular.VascularConfig(eye)
    
    vcfg.params['ArteryInPath'] = ArteryInPath
    vcfg.params['VeinInPath'] = VeinInPath
    vcfg.params['ArteryOutPath'] = ArteryOutPath
    vcfg.params['VeinOutPath'] = VeinOutPath
    
    if eye is not None:
        # vcfg.params['Domain']['MaculaRadius'] = eye.macula_radius*macula_fraction
        vcfg.params['Domain']['MaculaRadius'] = eye.macula_radius
        # vcfg.params['Domain']['MaculaRadius'] = 700.0
    else:
        vcfg.params['Domain']['MaculaRadius'] = 500.0  
    vcfg.params['Major']['PreSpacing'] = 5000.
    # Endpoint spacing used for the coursest scale
    vcfg.params['Major']['SpacingMax'] = 3000.  # 3000
    # Endpoint spacing used for the finest scale (150um by default; change to 500 for faster testing)
    vcfg.params['Major']['SpacingMin'] = 1500 # 
    # Number of length scales to model (spread across spacing max and min range above)
    vcfg.params['Major']['Refinements'] = 1
    vcfg.params['Major']['FrozenFactor'] = FrozenFactor
    vcfg.params["Actions"] = Actions
    # Macula resolutions
    # SpacingMax/SpacingMin define the vessel-free zone around the fovea.
    # Following the reference output, set them equal and Refinements to 1.
    # vcfg.params['Macula']['SpacingMax'] = vcfg.params['Domain']['MaculaRadius'] 
    # vcfg.params['Macula']['SpacingMin'] = vcfg.params['Domain']['MaculaRadius'] 
    # v = 750+np.random.normal(0.,50.) # 800-900
    vcfg.params['Macula']['SpacingMax'] = 800
    vcfg.params['Macula']['SpacingMin'] = 800
    vcfg.params['Macula']['Refinements'] = 1
    vcfg.params['Macula']['FlowFactor'] = FlowFactor
    vcfg.params['Optimizer']['Frozen'] = Frozen
    vcfg.params['Optimizer']['TargetStep'] = TargetStep
    vcfg.params['Optimizer']['MinTerminalLength'] = MinTerminalLength
    vcfg.quad = quad
    
    print(f'Written param file: {cfile}')
    vcfg.write(cfile,set_quad=set_quad,regulate_filepaths=regulate_filepaths)
    
    return cfile
    
def vascular_upper_lower(opath=None,lpath=None,input_graphs=None,convert_to_json=True,join_feeding=True,eye=None,
                         ArteryInPath_lower=None,VeinInPath_lower=None,ArteryOutPath_lower=None,VeinOutPath_lower=None,
                         ArteryInPath_upper=None,VeinInPath_upper=None,ArteryOutPath_upper=None,VeinOutPath_upper=None,
                         macula_fraction=1.,FlowFactor=1.,Actions="coarse;macula;resolve",FrozenFactor=0,
                         quiet=False,combine=True,plot=False):
                         
    """
    Use Retina library to generate vessel networks
    This requires generation of a configuration file and iterating over the upper and lower retina segments.
    """
    
    # Convert amira spatial graph files to json    
    # Order must be artery,lower; vein,lower; artery,upper; vein,lower
    default_input_graphs = [join(lpath,x) for x in ['retina_artery_lower.am','retina_vein_lower.am','retina_artery_upper.am','retina_vein_upper.am']]
    input_graphs = [ArteryInPath_lower,VeinInPath_lower,ArteryInPath_upper,VeinInPath_upper]
    for i,f in enumerate(input_graphs):
        if f is None:
            input_graphs[i] = amirajson.convert(default_input_graphs[i])
        elif f.endswith('.am'):
            input_graphs[i] = amirajson.convert(f)
        elif f.endswith('.json'):
            pass
        else:
            breakpoint()
    
    # Location for inputs
    ArteryInPath_lower = input_graphs[0]
    VeinInPath_lower = input_graphs[1]
    ArteryInPath_upper = input_graphs[2]
    VeinInPath_upper = input_graphs[3]
        
    # Define output locations
    if ArteryOutPath_lower is None:
        ArteryOutPath_lower = join(opath,os.path.basename(input_graphs[0].replace('.json','.csv'))) # join(opath,f'retina_artery_lower_cco.csv')
    if VeinOutPath_lower is None:
        VeinOutPath_lower = join(opath,os.path.basename(input_graphs[1].replace('.json','.csv'))) # join(opath,f'retina_vein_lower_cco.csv')
    if ArteryOutPath_upper is None:
        ArteryOutPath_upper = join(opath,os.path.basename(input_graphs[2].replace('.json','.csv'))) #  #join(opath,f'retina_artery_upper_cco.csv')
    if VeinOutPath_upper is None:
        VeinOutPath_upper = join(opath,os.path.basename(input_graphs[3].replace('.json','.csv'))) #  #join(opath,f'retina_vein_upper_cco.csv')        
        
    amfiles = []
    # Loop over upper and lower retina
    for i,quad in enumerate(['upper','lower']):
        cfile = join(opath,f'retina_{quad}_discs_params.json')
        
        if quad=='upper':
            ArteryInPath = ArteryInPath_upper
            VeinInPath = VeinInPath_upper
            ArteryOutPath = ArteryOutPath_upper
            VeinOutPath = VeinOutPath_upper
        elif quad=='lower':
            ArteryInPath = ArteryInPath_lower
            VeinInPath = VeinInPath_lower
            ArteryOutPath = ArteryOutPath_lower
            VeinOutPath = VeinOutPath_lower
        
        # Write a config that drives vessel generation.
        vascular_config(eye=eye,cfile=cfile, \
                        ArteryInPath=ArteryInPath,VeinInPath=VeinInPath, \
                        ArteryOutPath=ArteryOutPath,VeinOutPath=VeinOutPath, \
                        macula_fraction=macula_fraction,FlowFactor=FlowFactor, \
                        Actions=Actions,FrozenFactor=FrozenFactor,quad=quad)

        res = run_sim(cfile,quiet=quiet)  # run the simulation; segment start/end points and radii are written to CSV
        if res!=0:
            return False, amfiles, cfile, None
            
        # Convert csv output to amira graph format
        print('Converting CSV to AM: {}'.format(ArteryOutPath))
        # Connectivity is inferred from point coordinates and converted to the Amira structure.
        # Vessels are stored per segment as start/end points plus radius;
        # connected segments share a point (one segment's end is another's start), so coordinates reveal connectivity.
        ArteryOutPath_am = csv2amira(ArteryOutPath)  
        print('Converting CSV to AM: {}'.format(VeinOutPath))
        VeinOutPath_am = csv2amira(VeinOutPath)
        
        amfiles.append(ArteryOutPath_am)
        amfiles.append(VeinOutPath_am)        
        
    # Combine upper and lower retina outputs into a single network
    if combine:
        # Combine graphs into one file
        ofile = 'retina_cco.am'
        graph = combine_graphs.combine_cco(opath,amfiles,ofile)
        
        #graph = spatialgraph.SpatialGraph()
        #graph.read(join(opath,join(opath,ofile)))
    
        if join_feeding:
            print('Joining feeding vessels...')
            graph = join_feeding_vessels(graph)
            graph.write(join(opath,ofile))
            
        if plot:
            win_width,win_height = 6000,6000
            vis = graph.plot_graph(scalar_color_name='VesselType',bgcolor=[1.,1.,1.],show=False,block=False,win_width=win_width,win_height=win_height)
            vis.screen_grab(join(opath,f'artery_vein_cco.png'))
            vis.add_torus(centre=eye.optic_disc_centre,torus_radius=eye.optic_disc_radius,tube_radius=20.,color=[0.,0.,0.])
            vis.add_torus(centre=eye.fovea_centre,torus_radius=eye.fovea_radius,tube_radius=20.,color=[0.,0.,0.])
            vis.add_torus(centre=eye.macula_centre,torus_radius=eye.macula_radius,tube_radius=20.,color=[0.,0.,0.])
            domain_radius = (eye.domain[0,1]-eye.domain[0,0])/2.
            centre = eye.occular_centre.copy()
            centre[2] = 0.
            vis.add_torus(centre=centre,torus_radius=domain_radius,tube_radius=20.,color=[0.,0.,0.])
            vis.screen_grab(join(opath,f'artery_vein_overlay_cco.png'))
            vis.destroy_window()            
    
        return True, amfiles, ofile, graph
    else:
        return True, amfiles, None, None
    

def get_eye(geometry_file,create_new_geometry=False):

    """
    Helper to load eye geometry data stored in a pickle file
    """

    if create_new_geometry or geometry_file==None or geometry_file=='':
        ext = 35000./2.
        xoffset = 0
        domain = arr([[-ext+xoffset,ext+xoffset],[-ext,ext],[-ext,ext]]).astype('float')
        eye = Eye(domain=domain)
    else:
        eye = Eye()
        eye.load(geometry_file)
        
    return eye
    

def main(args):

    # Create directory structure
    lpath, cco_path, dataPath, surfacePath, embedPath, concPath = create_directories(args.path,args.name,overwrite_existing=args.overwrite_existing)

    # Load or create geometry
    geometry_file = join(dataPath,"retina_geometry.p")
    eye = get_eye(geometry_file,create_new_geometry=args.create_new_geometry)  # return the basic eye geometry settings

    ### Create L-system seed ###
    if args.create_lsystem:
        ofile = 'retina_lsystem.am' #join(dataPath,'retina_lsystem.am')
        combined_graph, mfiles = generate_lsystem(opath=dataPath,lpath=lpath,gfile=ofile,eye=eye)

    ### Run Retina sims ###
    cco_ofile = 'retina_cco.am' # default value
    if args.run_vascular:
        res, amfiles, ofile, graph = vascular_upper_lower(lpath=lpath,convert_to_json=args.convert_to_json,opath=cco_path,join_feeding=True,eye=eye,quiet=args.quiet,macula_fraction=args.macula_fraction)
        # res, amfiles, ofile, graph = vascular_upper_lower_kevin(lpath=lpath,convert_to_json=args.convert_to_json,opath=cco_path,join_feeding=True,eye=eye,quiet=args.quiet,macula_fraction=args.macula_fraction)
    else:
        graph = spatialgraph.SpatialGraph()
        graph.read(join(cco_path,cco_ofile))

    # ### Create capillary bed or directly join arteries to veins ###
    # if args.create_capillaries:
    #     # Directly connect venules to arterioles (quickest result)
    #     if args.direct_conn:
    #         graph = direct_arterial_venous_connection(cco_path,cco_ofile,None,graph=graph,write=False,displace_degen=True,geometry_file=geometry_file,eye=eye)
    #         cap_file = os.path.join(cco_path,cco_ofile.replace('.am','_a2v.am'))
            
    #     # Create capillary bed with voronoi tessellation
    #     else:
    #         graph = voronoi_capillary_bed(cco_path,cco_ofile,write=False,plot=False,displace_degen=True,geometry_file=geometry_file,eye=eye)
    #         cap_file = os.path.join(cco_path,cco_ofile.replace('.am','_vorcap.am'))
                    
    #     graph.write(cap_file)
    # else:
    #     # Create default file with no capillary bed
    #     cap_file = os.path.join(cco_path,cco_ofile.replace('.am','_a2v.am'))
    #     if not os.path.exists(cap_file):
    #         cap_file = os.path.join(cco_path,cco_ofile.replace('.am','_vorcap.am'))

    # # If arrived here with no graph loaded, then load the default one
    # if graph is None:
    #     graph = spatialgraph.SpatialGraph()
    #     graph.read(cap_file)

    # ### Run REANIMATE to get flow predictions ###
    # cap_file_r = cap_file.replace('.am','_reanimate.am')
    # # graph = flow_ordering(graph,cco_path=cco_path,rfile=os.path.basename(cap_file_r),run_reanimate=args.run_reanimate,arterial_pressure=args.arterial_pressure,venous_pressure=args.venous_pressure)
        
    # ### Sinusoidal fluctuations ###
    # if args.add_wriggle:
    #     # the graph below is 'retina_cco.am'
    #     sine_opath = os.path.join(cco_path, "retina_cco_sine.am")
    #     graph = sine_interpolate.apply_to_graph('',graph=graph,ofile=sine_opath,interp=True)
    #     cap_file_r_c = cap_file_r.replace('.am','_crawl.am')
    #     #graph.write(join(cco_path,cap_file_r_c))
    #     graph.write(cap_file_r_c)
        
    #     vis = graph.plot_graph(scalar_color_name='VesselType',show=False,block=False,win_width=args.win_width,win_height=args.win_height,bgcolor=[1.,1.,1.])
    #     vis.screen_grab(join(cco_path,'artery_vein_cco_sine.png'))
    #     vis.set_cylinder_colors(scalar_color_name='VesselType',cmap='gray',cmap_range=[0.,1.])
    #     vis.screen_grab(join(cco_path,'artery_vein_cco_sine_gray.png'))
    #     vis.destroy_window()
        
    #     # Re-run REANIMATE (only if not adding voronoi capillaries...)
    #     # Write .dat file to fixed location
    #     if args.direct_conn:
    #         graph = reanimate_sim(graph,opath=cco_path,ofile=os.path.basename(cap_file_r_c),a_pressure=args.arterial_pressure,v_pressure=args.venous_pressure)
    # else:
    #     cap_file_r_c = cap_file_r
        

def batch(args):

    if not os.path.exists(args.path):
        os.mkdir(args.path)

    for i in range(args.batch_offset,args.nbatch):
        cname = join(args.path,f'sim{str(i).zfill(8)}')
        args.name = cname
        main(args)
        

def create_parser():
    parser = argparse.ArgumentParser(prog='RetinaSim',description='For simulating retina vascular networks')
    parser.add_argument('--path', type=str, help='Output path',
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp_sim_workspace'))
    parser.add_argument('--name', type=str, default='test', help='Simulation name')
    parser.add_argument('--quiet', type=bool, default=True, help='Inhibit display of debugging output (default=True)')
    parser.add_argument('--batch', type=bool, default=False, help='Batch mode (boolean), default=False')
    parser.add_argument('--nbatch', type=int, default=1, help='Number of batches to generate')
    parser.add_argument('--batch_offset', type=int, default=0, help='Batch index to begin at')
    parser.add_argument('--overwrite_existing', type=bool, default=False, help='Overwrite existing data (default=False)')
    parser.add_argument('--create_lsystem', type=bool, default=True, help='Create new L-sysem data (otherwise load existing) (default=True)')
    parser.add_argument('--run_vascular', type=bool, default=True, help='Create new vascular simulation, using Retina library (otherwise load existing) (default=True)')
    parser.add_argument('--convert_to_json', type=bool, default=True, help='Convert Retina input to JSON (default=True)')
    # parser.add_argument('--run_reanimate', type=bool, default=False, help='Run REANIMATE for flow estimation (default=True)')
    # parser.add_argument('--diabetic', type=bool, default=False, help='Run diabetes capillary dropout simulation (default=False)')
    # parser.add_argument('--nart', type=int, default=0, help='Number of arterioles to occlude in diabetes simulation (default=False)')
    parser.add_argument('--create_capillaries', type=bool, default=False, help='Add capillary structures (default=True)')
    parser.add_argument('--direct_conn', type=bool, default=False, help='If creating capillary structures, directly connect arterioles to venuoles (alternatively, create voronoi capillary bed) (default=True)')
    # parser.add_argument('--simulate_injection', type=bool, default=False, help='Simulate fluorescein injection (default=False)')
    parser.add_argument('--create_new_geometry', type=bool, default=True, help='Generate new eye geoemtry values (otherwise load existing) (default=True)')
    # parser.add_argument('--create_surfaces', type=bool, default=True, help='Create new retina surface layer geometry (otherwise use existing) (default=True)')
    # parser.add_argument('--project_surface_to_sphere', type=bool, default=True, help='Project surfaces to spherical geometry (default=True)')
    # parser.add_argument('--project', type=bool, default=True, help='Project onto spherical geometry (default=True)')
    # parser.add_argument('--embed_volume', type=bool, default=False, help='Embed simulation into 3D pixel volume (default=False)')
    # parser.add_argument('--create_enface_image', type=bool, default=True, help='Create an OCT-A-style enface image (default=True)')
    parser.add_argument('--add_wriggle', type=bool, default=True, help='Overlay sinusoidal tortuosity to vessel paths (default=True)')
    parser.add_argument('--win_width', type=int, default=6000, help='Window width for screen grabs to file (default=6000 pixels)')
    parser.add_argument('--win_height', type=int, default=6000, help='Window height for screen grabs to file (default=6000 pixels)')
    # parser.add_argument('--arterial_pressure', type=float, default=52., help='Arterial pressure for flow simulations (default=52mmHg)')
    # parser.add_argument('--venous_pressure', type=float, default=20., help='Venous pressure for flow simulations (default=20mmHg)')
    parser.add_argument('--macula_fraction', type=float, default=0.01, help='Fraction of macula to regrow vasculature into (default=0.2)')

    return parser

if __name__=='__main__':

    parser = create_parser()
    args = parser.parse_args()

    # Single run
    if args.batch==False:
        main(args)
    # Batch run
    else:
        batch(args)
