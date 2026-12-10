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

def merge_slice_py( infiles, outfiles, stage=None, cp=None ):
    
    if cp is None:
        cp = get_default_config()
    if stage is None:
        stage = 'merge-slice-basecall-hyb'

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
    
    
    #
    tile_dict = {}
    for infile in infiles:
        (subdir, base, current_label, current_ext) = parse_rpath(infile)
        logging.info(f'handling {infile} base={base}')
        gho = joblib.load(infile)
        tile_dict[base] = gho


    logging.debug(f'Merged {len(infiles)} hyb to {outfile} ')
    joblib.dump(tile_dict, outfile)

    #outdf = make_tiledict_dataframe(tile_dict)
    #dir, base, label, ext = split_path(outfile)
    #outfile = os.path.join(dir, f'{base}.tsv')
    #logging.info(f'Writing merged data to TSV: {outfile} ')
    #outdf.to_csv(outfile, sep='\t')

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
                       stage=args.stage,  
                       cp=cp )
    (outdir, fname) = os.path.split(args.outfiles[0])
    logging.info(f'done processing output to {outdir}')