#!/usr/bin/env python
#
# merges tile files into stitched positions/slices
# needed to avoid scaling problems with very large experiments, 
# where total number of tiles exceeds argument length limits 
#
# Double-check parsed filename to ensure multiple position tile files
# have not been provided as arguments. 
#
# Assumes all data in input joblib goes into tile-indexed dict. 
# 
# If transforms have been given as a template, and x and y columns are
# present, apply the transform to create new columns. 
#  

import argparse
import joblib
import logging
import os
import re
import sys

import datetime as dt
from configparser import ConfigParser

import numpy as np

from barseq.core import *
from barseq.utils import *
from barseq.imageutils import *

def merge_slice_py( infiles, outfiles, template=None, stage=None, cp=None ):
    
    if cp is None:
        cp = get_default_config()
    if stage is None:
        stage = 'merge-tform-slice-hyb'

    # We know arity is single, so we can grab the single outfile
    #  
    outfile = outfiles[0]
    (outdir, file) = os.path.split(outfile)
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
        logging.debug(f'made outdir={outdir} for outfile={outfile}')

    # Get parameters
    logging.info(f'handling stage={stage} to outdir={outdir}')
    image_regex = cp.get('experiment', 'position_regex')
    position_group = cp.getint('barseq', 'position_group')
    column_group = cp.getint('barseq', 'column_group')
    row_group = cp.getint('barseq', 'row_group')

    tforms_final = None
    if template is not None:
        tforms_final = joblib.load(template)
        logging.debug(f'Loaded tforms_final for {len(tforms_final)} tiles.')
    else:
        logging.debug(f'No template given.')

    tile_dict = {}
    for infile in infiles:
        (subdir, base, current_label, current_ext) = parse_rpath(infile)
        logging.info(f'handling {infile} base={base}')
        data = joblib.load(infile)
        if tforms_final is not None:
            tform=tforms_final[base]
            try:        
                [x,y]=apply_transform(tform, data['lroi_y'],data['lroi_x']) 
                data['lroi10x_x']=x
                data['lroi10x_y']=y
            except KeyError as ke:
                logging.debug('No lroi_x/y keys. bcseq-soma?')        
        tile_dict[base] = data

    logging.debug(f'Merged {len(infiles)} to {outfile} ')
    joblib.dump(tile_dict, outfile)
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

    parser.add_argument('-t', '--template', 
                    metavar='template', 
                    default=None, 
                    required=False,
                    type=str, 
                    help='tform_final template')

    parser.add_argument('-i','--infiles',
                        metavar='infiles',
                        nargs ="+",
                        type=str,
                        help='File[s] to be handled.') 

    parser.add_argument('-o','--outfiles', 
                    metavar='outfiles',
                    default=None, 
                    nargs ="+",
                    type=str,  
                    help='Output file[s]. ') 
       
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

    merge_slice_py( infiles=args.infiles, 
                       outfiles=args.outfiles,
                       template=args.template, 
                       stage=args.stage,  
                       cp=cp )
    (outdir, fname) = os.path.split(args.outfiles[0])
    logging.info(f'done processing output to {outdir}')