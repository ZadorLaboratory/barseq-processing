#!/usr/bin/env python
#
# Do basecalling on batches of images.
# Use segment template to assign local_cell_id
#

import argparse
import logging
import math
import os
import re
import pprint
import sys

import datetime as dt

from configparser import ConfigParser
import joblib

import matplotlib.pylab as plt
import numpy as np

from skimage import color
from skimage.exposure import rescale_intensity
from skimage.measure import label, regionprops, regionprops_table
from skimage.morphology import extrema, binary_dilation
from skimage.util import img_as_float

from barseq.utils import *
from barseq.imageutils import *

def basecall_cellid_hyb_ski( infiles, outfiles, template=None, stage=None, cp=None):
    '''
    Handle single tile. For current hyb, should be single infile. 
    '''
    if cp is None:
        cp = get_default_config()

    if stage is None:
        stage = 'basecall-hyb'

    # We know arity is single, so we can grab the outfile 
    outfile = outfiles[0]
    (outdir, file) = os.path.split(outfile)
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
        logging.debug(f'made outdir={outdir}')

    # We know input is single, so we can grab the infile 
    infile = infiles[0]

    # Get general parameters
    logging.info(f'handling stage={stage} to outdir={outdir}')
    resource_dir = os.path.abspath(os.path.expanduser( cp.get('barseq','resource_dir')))

    stage_mode = cp.get(stage,'stage_mode')
    image_type = cp.get(stage, 'image_type')
    image_channels = cp.get(image_type, 'channels').split(',')
    image_regex = cp.get('barseq','image_regex')
    position_group = cp.getint('barseq','position_group')
    logging.debug(f'resource_dir={resource_dir} image_type={image_type} image_channels={image_channels}')

    # Microscope/experiment params
    microscope_profile = cp.get('experiment','microscope_profile')
    thresh_str = cp.get( microscope_profile, f'threshold_{stage_mode}')
    prominence_str = cp.get( microscope_profile, f'prominence_{stage_mode}')
    logging.debug(f'params. thresh_str={thresh_str} prominence_str={prominence_str} evaluating... ')
    thresh = eval( thresh_str )
    prominence = eval( prominence_str )
    all_genes_channel = cp.get( stage_mode, 'all_genes_channel')
    channel_names =  get_config_list(cp, stage_mode, 'channels')
    all_genes_chidx = channel_names_index_map(all_genes_channel, channel_names)
    logging.debug(f'all_genes_chidx={all_genes_chidx} thresh={thresh} prominence={prominence}')

    # Stage-specific tool params   
    relaxed = cp.getboolean( stage, 'relaxed')
    no_deconv = cp.getboolean( stage, 'no_deconv')
    filter_overlap = cp.getint( stage, 'filter_overlap')
    num_c = cp.getint( stage, 'num_c')
    trim = cp.getint(stage, 'trim')
    cropf = cp.getfloat(stage, 'cropf')

    logging.info(f'handling {len(infiles)} input files e.g. {infiles[0]} ')
    (dirpath, base, file_label, ext) = split_path(os.path.abspath(infiles[0]))
    (prefix, subdir) = os.path.split(dirpath)
    logging.debug(f'dirpath={dirpath} base={base} ext={ext} prefix={prefix} subdir={subdir}')

    (dirpath, base ) = os.path.split(infile)
    ( base, ext ) = os.path.splitext(base)
    m = re.search(image_regex, base)
    if m is not None:
        pos_id = m.group(position_group)
    else:
        logging.error(f'Unable to extract position index from file base: {base}')
        sys.exit(2)
    logging.info(f'handling pos_id={pos_id}')

    #hyb_raw=tfl.imread(os.path.join(hybseq[0]), key=range(0,num_c,1))
    readchannels = list(range(0,num_c))
    hyb_2=read_image(infile, channels=readchannels)
    
    # Handle case of 1-channel image. 
    if len(hyb_2.shape) == 2:
        hyb_2 = np.expand_dims(hyb_2, axis=0)

    hyb_2[all_genes_chidx,:,:] = 0  
    logging.debug(f'basecalling {infile} hyb_2.shape = {hyb_2.shape} all_genes_chidx = {all_genes_chidx} thresh={thresh} prominence={prominence}')
    
    lroi_x=[]
    lroi_y=[]
    id_t=[]
    sig_t=[]
    mask = np.zeros_like(hyb_2)
    for n in range(num_c):
        if n == all_genes_chidx:
            mask[n, :, :] = 0
            continue
        else:
            a = hyb_2[n,:,:].copy()
            a_mask = a > thresh[n]
            a_masked = a * a_mask
            a_max = extrema.h_maxima(a_masked, prominence[n])
            label_peaks = label(a_max)
            m = regionprops(label_peaks, a_masked)
            mask[n,:,:] = uint16m(binary_dilation(a_max))
            [lroi_x, lroi_y, id_t, sig_t] = quantify_peaks( lroi_x, lroi_y, id_t, sig_t, m, hyb_2, all_genes_chidx)

    # Write mask_hyb image. 
    (dirpath, base ) = os.path.split(infile)
    (base,ext) = os.path.splitext(base)
    ext = ext[1:]
    of = os.path.join( outdir, f'{base}.mask_hyb.{ext}' )
    logging.debug(f'Writing mask to {of}')
    write_image(of, mask)

    gene_map = np.zeros(hyb_2.shape[1:], dtype=np.uint8)
    for ch_idx in range(len(lroi_x)):
        for k in range(len(lroi_x[ch_idx])):
            r = int(round(lroi_x[ch_idx][k]))
            c = int(round(lroi_y[ch_idx][k]))
            gene_map[r, c] = id_t[ch_idx][k] + 1  # +1 so background stays 0

    # Write out gene map. 
    of = os.path.join( outdir, f'{base}.basecall_map_hyb.{ext}' )
    logging.debug(f'Writing basecall map to {of}')
    write_image(of, gene_map)
    
    # Flatten and convert to numpy arrays...
    lroi_x = flat_np_list(lroi_x)
    lroi_y = flat_np_list(lroi_y)
    id_t = flat_np_list(id_t)
    sig_t = flat_np_list(sig_t)

    #Assign local_cell_id from template
    mask = np.asarray(read_image(template)).astype(np.int64)
    # From transform-cellid-hyb
    #  rows = np.asarray(tile_basecalls['lroi_x'])  # axis-0 (row, y)
    #  cols = np.asarray(tile_basecalls['lroi_y'])  # axis-1 (col, x)
    local_cell_id = np.asarray(get_cellid(mask, lroi_x, lroi_y), dtype=np.int64)

    data_dict = {"lroi_x":  lroi_x, 
                 "lroi_y": lroi_y, 
                 "gene_id": id_t, 
                 "signal": sig_t,
                 "local_cell_id" : local_cell_id 
                 }

    logging.debug(f'got result: lroi_x={len(lroi_x)}, lroi_y={len(lroi_y)}, id_t={len(id_t)}, sig_t={len(sig_t)}, local_cell_id={len(local_cell_id)} ')

    # Write out joblib
    logging.info(f'Writing results to {outfile}')
    joblib.dump(data_dict, outfile)


def flat_np_list(xss):
    flat_list = [ x for xs in xss for x in xs ]
    return np.array(flat_list)


def quantify_peaks(lroi_x, lroi_y, id_t, sig_t, m, hyb_2, all_genes_chidx):
    """
    Basecalling function:
    1. Based on the regionprops results per tile, this function creates hyb basecalling output and 
       decodes the gene
    2. Returns the basecall output to the calling function
    """
    # make channe_to_gene map
    # skip all_genes_chidx 
    ch_to_gene = {}
    to_channel = 0
    for i in range(len(hyb_2)):
        if i == all_genes_chidx:
            pass
        else:
            ch_to_gene[i] = to_channel
            to_channel += 1 
    logging.debug(f'quantify_peaks channel mappings: {ch_to_gene}')
    sig1=[]
    lroi1_x=[]
    lroi1_y=[]
    id1=[]
    # ch_to_gene={0:0, 1:1, 3:2}  # skip all_genes_ch=2
    for i, peaks in enumerate(m):
        lroi1_x.append(peaks.centroid[0])
        lroi1_y.append(peaks.centroid[1])
        sig1.append(peaks.intensity_max)
        peaks_s = print_regionprop(peaks)
        id1.append( ch_to_gene[ np.argmax( hyb_2[:, peaks.coords[0][0], peaks.coords[0][1]]) ])
    lroi_x.append(lroi1_x)
    lroi_y.append(lroi1_y)
    id_t.append(id1)
    sig_t.append(sig1)
    return(lroi_x, lroi_y, id_t, sig_t)

def print_regionprop(prop):
    s = ''
    s += f'\n  coords[0][0] = {prop.coords[0][0]}'
    s += f'\n  coords[0][1] = {prop.coords[0][1]}'
    s += f'\n  orientation={prop.orientation}'
    return s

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

    basecall_cellid_hyb_ski( infiles=args.infiles,
                      outfiles=args.outfiles,
                      template=args.template,  
                      stage=args.stage,  
                      cp=cp )
    
    logging.info(f'done processing output to {args.outfiles[0]}')

