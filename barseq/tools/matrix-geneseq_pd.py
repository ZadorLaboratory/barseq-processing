#!/usr/bin/env python
#
# Aggregate geneseq data and create expression matrix. 
# Assign gene names to gene_id
# Move to saving Pandas dataframe directly as joblib. 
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
    #         merge/hyb/slices_geneseq.joblib 
    #
    #   outputs:
    #         merge/hyb/matrix_geneseq.joblib 
    #         merge/hyb/matrix_geneseq_df.joblib
    # 


    MATRIX_COLUMNS = ['cell_id','gene']

    if cp is None:
        cp = get_default_config()

    if stage is None:
        stage = 'matrix-geneseq'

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
    codebook_file = cp.get(stage_mode ,'codebook_file')
    codebook = pd.read_csv(os.path.join(resource_dir, codebook_file), sep='\t', index_col=0)
    
    codebook_map = codebook['gene'].to_dict()

    data=joblib.load(infile)

    df = make_slice_dataframe(data)
    df['gene'] = df['gene_id'].map(codebook_map)
    fdf = df[ MATRIX_COLUMNS ]
    gbdf = fdf.groupby( MATRIX_COLUMNS , observed=True).size().reset_index(name='count')
    expmat = gbdf.pivot(index=MATRIX_COLUMNS[0], columns=MATRIX_COLUMNS[1], values='count') 
    expmat.fillna(0.0, inplace=True) 
    expmat = expmat.astype(int)

    matrix_out = expmat
    #matrix_out = {}
    #matrix_out['expmat'] =  expmat.to_numpy()
    #matrix_out['genes'] =  list(expmat.columns)
    #matrix_out['cell_id'] = list(expmat.index)

    logging.info(f'Writing dataframe to joblib: {outfile} ')
    joblib.dump( matrix_out, outfile,)

    dir, base, label, ext = split_path(outfile)
    outfile = os.path.join(outdir, f'{base}_df.tsv')
    logging.info('Writing dataframe as TSV: {outfile}...')
    matrix_out.to_csv(outfile, sep='\t')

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
