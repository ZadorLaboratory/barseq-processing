#!/usr/bin/env python
#
# Aggregate bcseq data and create expression matrix (table) 
# Generate barcode sequence string. 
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

def make_matrix_py(infiles, outfiles, stage=None, cp=None):
    #   cycleset map 
    #         arity=single
    #         so inputs will be (flat list of all files from first cycle)
    #   inputs:  
    #         merge/hyb/slices_bcseq.joblib 
    #
    #   outputs:
    #         merge/hyb/matrix_bcseq.joblib 
    #         merge/hyb/matrix_bcseq_df.joblib
    # 

    MATRIX_COLUMNS = ['cell_id','gene']

    if cp is None:
        cp = get_default_config()

    if stage is None:
        stage = 'matrix-bcseq'

    logging.info(f'infiles={infiles} outfiles={outfiles} stage={stage}')

    # We know infiles are single, so grab first
    infile = infiles[0]

    # We know arity is single, so we can grab the outfile 
    outfile = outfiles[0]
    (outdir, file) = os.path.split(outfile)
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
        logging.debug(f'made outdir={outdir}')

    # Get parameters
    logging.info(f'handling stage={stage} to outdir={outdir}')
    stage_mode = cp.get(stage, 'stage_mode')
    resource_dir = os.path.abspath(os.path.expanduser( cp.get('barseq','resource_dir')))
    channel_names = get_config_list(cp, stage_mode, 'channels')
    basecall_channels = get_config_list(cp, stage_mode, 'basecall_channels')
    ch_idx = channel_names_index_map(basecall_channels, channel_names)

    # basecall character starts at 1. 
    basecall_dict = {}
    for i, b in enumerate( basecall_channels ):
        basecall_dict[i+1] = b

    data=joblib.load(infile)
    for slice_id in data.keys():
        slice_data = data[slice_id]
        slist = []
        for seq_array in slice_data['seq']:
            sequence = ''.join( [ basecall_dict[x] for x in seq_array ]  ) 
            slist.append(sequence)
        data[slice_id]['sequence'] = np.array(slist)
    

    logging.info(f'Writing data to joblib: {outfile} ')
    joblib.dump( matrix_out, outfile)

    dir, base, label, ext = split_path(outfile)
    outfile = os.path.join(outdir, f'{base}_df.tsv')
    logging.info('Writing out to {outfile}...')
    expmat.to_csv(outfile, sep='\t')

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

    make_matrix_py(     infiles=args.infiles, 
                          outfiles=args.outfiles,
                          stage=args.stage,  
                          cp=cp )
    
    logging.info(f'done processing output to {args.outfiles[0]}')
