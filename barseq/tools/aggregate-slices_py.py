#!/usr/bin/env python
#
# Aggregates slice files. Assigns global cell_id
# Indexes by slice-level tilename
# Assign slice_id
# 
import argparse
import joblib
import logging
import math
import os
import re
import pprint
import sys
import datetime as dt
from configparser import ConfigParser

import numpy as np
from natsort import natsorted as nsort

from barseq.utils import *
from barseq.imageutils import *

def aggregate_slices_py(infiles, outfiles, template=None, stage=None, cp=None):

    if cp is None:
        cp = get_default_config()

    if stage is None:
        stage = 'aggregate-slices-hyb'

    logging.info(f'infiles={infiles} outfiles={outfiles} template={template} stage={stage}')

    # Infiles will be all slices, one file per slice. 

    # We know arity is single, so we can grab the outfile 
    outfile = outfiles[0]
    (outdir, file) = os.path.split(outfile)
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
        logging.debug(f'made outdir={outdir}')

    # Get parameters
    logging.info(f'handling stage={stage} to outdir={outdir}')
    resource_dir = os.path.abspath(os.path.expanduser( cp.get('barseq','resource_dir')))
    image_regex = cp.get('experiment', 'position_regex')
    position_group = cp.getint('barseq', 'position_group')
    column_group = cp.getint('barseq', 'column_group')
    row_group = cp.getint('barseq', 'row_group')
    starting_fov_idx = cp.getint(stage, 'starting_fov_idx')
    dummy_cell_num = cp.getint(stage, 'dummy_cell_num')
    starting_slice_idx = cp.getint(stage, 'starting_slice_idx')

    # Load template to get canonical list of tilenames
    segmentation = joblib.load(template)
    tilename_list = nsort( list(segmentation.keys() ))

    # Load input data from first position 
    data = joblib.load(infiles[0])

    # Build empty slice-oriented dict, with superset of all column
    # keys. 
    # Abstracted to work with all modalities and columns.   
    
    samp_keys = set()
    for tile in list(data.keys()):
        for key in data[tile].keys():
            samp_keys.add(key)
    samp_keys.add( 'cell_id')
    samp_keys.add( 'slice_id')    
    samp_keys = list(samp_keys)

    # Handle (global) cell_id and slice_id assignment 
    pos_idx_map = make_pos_idx_map(tilename_list, image_regex, position_group)
    n_slices =  len( set ( list( pos_idx_map.values() ) ) ) 

    # Initialize empty lists for all tiles per slice. 
    slice_dict = {}
    for i in range(0, n_slices):
        slice_dict[i] = {}
        for k in samp_keys:
            slice_dict[i][k] = []

    for infile in infiles:
        data = joblib.load(infile)
        logging.debug(f'handling infile = {infile}')

        for i, tilename in enumerate(tilename_list): 
            logging.debug(f'handling {tilename} idx={i}')
            pos_idx = pos_idx_map[tilename]
            logging.debug(f'pos_idx = {pos_idx} for tilename {tilename}')
            pos_id = pos_idx + starting_slice_idx
            tiledata = data[tilename]
            n = len(tiledata['local_cell_id'])
            cellid_global = tiledata['local_cell_id'] + i * starting_fov_idx * dummy_cell_num
            tiledata['cell_id'] = cellid_global
            tiledata['slice_id'] = np.full(n, pos_id )
            for k in list( tiledata.keys()): 
                slice_dict[pos_idx][k].append( tiledata[k] )

    slice_out = {}
    for slice_idx in list(slice_dict.keys()):
        slice_out[slice_idx] = {}
        for k in slice_dict[slice_idx].keys():
            slice_out[slice_idx][k] = np.concatenate( slice_dict[slice_idx][k] )
  
    logging.info(f'Writing output to {outfile}')
    joblib.dump(slice_out, outfile)

    outdf = make_tiledict_dataframe(slice_out)
    dir, base, label, ext = split_path(outfile)
    outfile = os.path.join(dir, f'{base}_df.tsv')
    logging.info(f'Writing data to TSV: {outfile} ')
    outdf.to_csv(outfile, sep='\t')

    logging.info(f'Done.')
   


if __name__ == '__main__':
    FORMAT='%(asctime)s (UTC) [ %(levelname)s ] %(filename)s:%(lineno)d %(name)s.%(funcName)s(): %(message)s'
    logging.basicConfig(format=FORMAT)
    logging.getLogger().setLevel(logging.WARN)
    
    parser = argparse.ArgumentParser()
      
    parser.add_argument('-d', '--debug', 
                        action="store_true", 
                        dest='debug', 
                        help='debug logging')

    parser.add_argument('-v', '--verbose', 
                        action="store_true", 
                        dest='verbose', 
                        help='verbose logging')

    parser.add_argument('-c','--config', 
                        metavar='config',
                        required=False,
                        default=os.path.expanduser('~/git/barseq-processing/etc/barseq.conf'),
                        type=str, 
                        help='config file.')
    
    parser.add_argument('-s','--stage', 
                    metavar='stage',
                    default=None, 
                    type=str, 
                    help='label for this stage config')

    parser.add_argument('-t','--template', 
                    metavar='template',
                    default=None,
                    required=False, 
                    type=str, 
                    help='label for this stage config')
    
    parser.add_argument('-i','--infiles',
                        metavar='infiles',
                        nargs ="+",
                        type=str,
                        help='All image files to be handled.') 

    parser.add_argument('-o','--outfiles', 
                    metavar='outfiles',
                    default=None, 
                    nargs ="+",
                    type=str,  
                    help='outfile. ')
       
    args= parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        loglevel = 'debug'
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)   
        loglevel = 'info'
    
    cp = ConfigParser()
    cp.read(args.config)
    cdict = format_config(cp)
    logging.debug(f'Running with config={args.config}:\n{cdict}')
          
    datestr = dt.datetime.now().strftime("%Y%m%d%H%M")

    aggregate_slices_py(  infiles=args.infiles, 
                          outfiles=args.outfiles,
                          template=args.template, 
                          stage=args.stage,  
                          cp=cp )
    logging.info(f'done processing output to {args.outfiles[0]}')
