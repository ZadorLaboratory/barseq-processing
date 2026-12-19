#
#  Library to abstract out image handling.
#  Image comparison for result validation. 
#  Channel labelling and lookup. 
#  Utility functions for coordinate handling with nested/stitched FOVS. 
#  Overlap calculation algorithm(s) 
#  May allow substitution of file formats and tiff/imageio versions.
#  Will only work if version compatibility with the various tool environments is tolerant. 
#
#  Our standard is CHANNEL-FIRST   ( 5, 3200, 3200 )
#  channel, row, column    CXY
#
import logging
import os
import re

import tifffile
from tifffile import imread, imwrite, TiffFile, TiffWriter

import imageio.v3 as iio
import numpy as np

from barseq.utils import *

MAX_CHANNELS = 10
MIN_PIXELS = 100
SIM_THRESH = .95 

def channel_names_index_map(select_channels, image_channels):
    '''
    Given ordered channel name list and list of desired channels, 
    return index list to pull from input image. 

    image_channels = ['GFP', 'YFP', 'TxRed', 'Cy5', 'DAPI', 'BF']
    select_channels = ['GFP', 'YFP', 'TxRed', 'Cy5']
    ->
    [0,1,2,3]

    select_channels = ['TxRed', 'GFP', 'YFP', 'Cy5']
    -> [2,0,1,3]

    If query is single, return single answer. 

    '''
    idx_list = []
    # If parameter is a single channel, adjust for rest of mapping. 
    is_single = False
    if isinstance(select_channels, str):
        select_channels = [ select_channels ]
        is_single = True

    for selname in select_channels:
        try:
            ch_idx = image_channels.index(selname)
            idx_list.append(ch_idx)
        except ValueError as ve:
            logging.error('Channel name {selname} not in image_channels={image_channels}. Check config. ')
            raise
    if is_single:
        return idx_list[0]
    else:
        return idx_list

def channel_names_id_reverse_map(channel_list):
    '''
        Given channel list make map to id (starting from 1)
        [G,T,A,C]
        ->
        { 1 : 'G',
          2 : 'T',
          3 : 'A',
          4 : 'C',
          }
    '''
    reverse_map = {}
    for i, x in enumerate(channel_list):
        reverse_map[i + 1] = x
    return reverse_map        



def read_image(infile, channels=None):
    '''
    BARseq standard image interface. 
    Intended to abstract out underlying formats and libraries. 
    image is numpy.ndarray, where shape = (channel, y|height , x|width )
    channels is list of integer *indexes*, starting at 0. 

    Caller is responsible for converting Channel numbers to indexes (i.e. C - 1)
    '''
    np_array = iio.imread(infile)
    #logging.debug(f'read image shape={np_array.shape} from {infile}')
    if channels is not None:
        if len(channels) == 1:
            new_array = np_array[channels[0]]
        else:
            new_array = np.ndarray( ( len(channels), np_array.shape[1], np_array.shape[2] ) ) 
            for i, channel in enumerate( channels ):
                new_array[i] = np_array[channel]
                logging.debug(f'reading channel idx={channel}')
        np_array = new_array
    return np_array

def write_image(outfile, np_array, photometric='minisblack'):
    '''
    BARseq standard image interface. 
    Intended to abstract out underlying formats and libraries. 
    image is numpy.ndarray, where shape = (channel, y|height , x|width )
    Assuming tif plugin, photometric = [ 'minisblack' | 'miniswhite'| 'rgb' ]
    '''
    # iio.v3 syntax. pass args as-is to underlying plugin
    iio.imwrite( outfile, np_array, photometric=photometric )
    
    # iio v2 syntax explicitly create plugin_kwargs dict. 
    #iio.imwrite( outfile, np_array, plugin_kwargs={"photometric": photometric})
    logging.debug(f'wrote image shape={np_array.shape} photometric={photometric} to {outfile}')


def do_compare_images(infile1, infile2):
    '''
    Filename input. 
    '''
    a = read_image(infile1)
    b = read_image(infile2)
    images_identical, s , min_similarity = compare_images(a,b)
    return images_identical, s , min_similarity

def compare_image_matrix(im1, im2, chidx=0):

    s = ''
    images_identical = True
    images_similar = True
    min_similarity = 1.0

    # min()
    amin = int(im1.min())
    bmin = int(im2.min())
    dp = calc_proportion(amin, bmin)
    if dp < min_similarity:
        min_similarity = dp
    if dp >= SIM_THRESH:
        msg = f'   [{chidx}]: np.min() {dp} similar.\n'
        s += msg
        logging.info(msg)
    else :
        msg = f'   [{chidx}]: np.min() {dp} NOT similar.\n'
        s += msg
        images_similar = False

    # max()
    amax = int(im1.max())
    bmax = int(im2.max())
    dp = calc_proportion(amax, bmax)
    if dp < min_similarity:
        min_similarity = dp

    if dp >= SIM_THRESH:
        msg = f'   [{chidx}]: np.max() {dp} similar.\n'
        s += msg
        logging.info(msg)
    else :
        msg = f'   [{chidx}]: np.max() {dp} NOT similar.\n'
        s += msg
        images_similar = False

    # mean()
    amean = int(im1.mean())
    bmean = int(im2.mean())
    dp = calc_proportion(amean, bmean)
    if dp < min_similarity:
        min_similarity = dp

    if dp >= SIM_THRESH:
        msg =f'   [{chidx}]: np.mean() {dp} similar.\n'
        s += msg
        logging.info(msg)
    else :
        msg = f'   [{chidx}]: np.mean() {dp} NOT similar.\n'
        images_similar = False
        s += msg
        logging.info(msg)

    return images_similar, s, min_similarity


def compare_images( a, b):
    '''
    Direct image array input.
    Characterize the differences between two images. 
    Return True if they are *substantially* the same, False otherwise. 
    '''

    images_identical = True
    min_similarity = 1.0

    s = ''
    # type
    ta = type(a)
    tb = type(b)
    if ta != tb:
        images_identical = False
        msg = f'Data type differs: {ta} != {tb}\n'
        logging.info(msg)
        s += msg
        return images_identical, s , min_similarity
    else:
        msg = f'Data type same: {ta}\n'
        s += msg
        logging.debug(msg)
    
    # shape
    sa = a.shape
    sb = b.shape
    if len(sa) != len(sb):
        images_identical = False
        msg = f'Shape length differs: {sa} != {sb}\n'
        logging.info(msg)
        s += msg
        return images_identical, s , min_similarity
    else:
        msg = f'Same shape length: len({sa}) == len({sb}) -> {len(sa)}\n'
        s += msg
        logging.debug(msg) 

    # shape dimension values
    for i,d in enumerate(sa):
        da = sa[i]
        db = sb[i]
        if da != db:
            images_identical = False
            msg = f'shape[{i}] value differs: {da} != {db}\n'
            logging.info(msg)
            s += msg
            return images_identical, s , min_similarity
    msg = f'Same shape dimension values: {sa}\n'
    s += msg
    logging.debug(msg)

    # channels, axes sanity check. 
    if len(sa) == 3: 
        if sa[0] > MAX_CHANNELS:
            images_identical = False
            msg = f'First dimension too large for channels {sa[0]} > {MAX_CHANNELS}\n'
            s += msg
            logging.info(msg)
            return images_identical, s , min_similarity
        else:
            msg = f'First dimension consistent with channels: {sa[0]}\n'
            s += msg
            logging.debug(msg)
        if (sa[1] < MIN_PIXELS ) or (sa[2] < MIN_PIXELS):
            images_identical = False
            msg = f'Second or third dimension to small for pixels: {sa[1]} {sa[2]}\n'
            s += msg
            logging.info(msg)
            return images_identical, s , min_similarity
        else:
            msg = f'Dimensions 2,3 consistent w/ axes: {sa[1]} x {sa[2]}\n'
            s += msg
            logging.debug(msg)

        # Compare matrix statistics. min(), max(), mean(), median()
        # Measure is 90% similar.  
        # axis = 1 is rows, axis = 0 is columns
        images_similar = True
        for chidx in range(0, a.shape[0]):
            msg = f'checking channel {chidx}...\n'
            s += msg
            logging.debug(msg)
            ia = a[chidx]
            ib = b[chidx]

            images_similar, s , min_similarity = compare_image_matrix(ia, ib, chidx)

    elif len(sa) == 2:
        if (sa[0] < MIN_PIXELS ) or (sa[0] < MIN_PIXELS):
            images_identical = False
            msg = f'First and second dimension to small for pixels: {sa[0]} {sa[1]}\n'
            s += msg
            logging.info(msg)
            return images_identical, s , min_similarity 
        else:
            msg = f'Dimensions 1,2 consistent w/ axes: {sa[0]} x {sa[1]}\n'
            s += msg
            logging.debug(msg)                   

        images_similar, s , min_similarity = compare_image_matrix(a, b)

    # if overall sum() is identical, the images are exactly identical. 
    if a.sum() == b.sum():
        msg = f'Same full image sum: {int(a.sum())} Images are precisely identical.\n'
        s += msg
        logging.info(msg)
        return images_identical, s , min_similarity
    else:
        dp = calc_proportion(a.sum(), b.sum())
        if dp < min_similarity:
            min_similarity = dp
        images_identical = False
        msg = f'np.sum() {dp} similar-> detailed comparison...\n'
        s += msg
        logging.info(msg)




    # Summary
    if images_similar:
        msg = f'Images similar at {SIM_THRESH} level. min_similarity={min_similarity}'
        s += msg
        logging.info(msg)
    else:
        msg = f'Images NOT similar at {SIM_THRESH} level. min_similarity={min_similarity}'
        s += msg
        logging.info(msg)

    return images_identical, s , min_similarity

#   
# Ashlar-specific image handling.
#
    
def write_mosaic(mosaic, outfile):
    #for ci, channel in enumerate(self.mosaic.channels):
    #channel = 0
    if self.verbose:
        logging.info(f"Assembling channel {channel}:")
    img = self.mosaic.assemble_channel(channel)
    img = uint16m(img)
    images.append(img)
    img = None
    #(dirpath, base, ext) = split_path(self.outpath)
    #outfile = os.path.join(dirpath, f'{base}.{channel}.{ext}')
    logging.debug(f'Added channel {channel} to image list.')

    fullimage = np.dstack(images)
    logging.debug(f'dstack() -> {fullimage.shape}')
    # produces e.g. shape = ( 3200,3200,5)
    fullimage = np.rollaxis(fullimage, -1)
    logging.debug(f'rollaxis() -> {fullimage.shape}')
    # produces e.g. shape = ( 5, 3200, 3200)  
    

#    
#  Bardensr specific image handling.
#
def bd_read_images(infiles, R, C, trim=None, cropf=None ):
    '''
    specialized image handling for bardensr with crop/trim 
    might be useful elsewhere...
    
    '''
    I = []
    for infile in infiles:
        for j in range(C):
            I.append( np.expand_dims( read_image( infile, channels=[j]), axis=0))
    I=np.array(I)
    if cropf is not None:
        logging.debug(f'cropping image by: {cropf}')
        nx = np.size(I,3)
        ny = np.size(I,2)
        I = I[ :, :, round(ny*cropf):round(ny*(1-cropf)), round(nx*cropf):round(nx*(1-cropf)) ]
    elif trim is not None:
        logging.debug(f'trimming image by: {trim}')
        I = I[:, :, trim:-trim, trim:-trim]
    else:
        logging.debug(f'no mods requests. returning all channels.')
    logging.debug(f'created image stack dimensions={I.shape}')
    return I


def bd_read_image_set(infiles, R, C, trim=None, cropf=None ):
    '''
    specialized image handling for bardensr with crop/trim 
    assumes input is set of multiple cycles images for single tile

    '''
    I = []
    #for i in range(1, R+1):
    for infile in infiles:
        # logging.debug(f'reading {infile}')
        for j in range(C):
            I.append( np.expand_dims( read_image( infile, channels=[j]), axis=0))
    I=np.array(I)
    if cropf is not None:
        logging.debug(f'cropping image by: {cropf}')
        nx = np.size(I,3)
        ny = np.size(I,2)
        I = I[ :, :, round(ny*cropf):round(ny*(1-cropf)), round(nx*cropf):round(nx*(1-cropf)) ]
    elif trim is not None:
        logging.debug(f'trimming image by: {trim}')
        I = I[:, :, trim:-trim, trim:-trim]
    else:
        logging.debug(f'no mods requests. returning all channels.')
    return I

def bd_read_image_single(infile, R, C, trim=None, cropf=None ):
    '''
    specialized image handling for bardensr with crop/trim 
    might be useful elsewhere...
    
    '''
    I = []
    for i in range(1, R+1):
        for j in range(C):
            I.append( np.expand_dims( read_image( infile, channels=[j]), axis=0))
    I=np.array(I)
    if cropf is not None:
        logging.debug(f'cropping image by: {cropf}')
        nx = np.size(I,3)
        ny = np.size(I,2)
        I = I[ :, :, round(ny*cropf):round(ny*(1-cropf)), round(nx*cropf):round(nx*(1-cropf)) ]
    elif trim is not None:
        logging.debug(f'trimming image by: {trim}')
        I = I[:, :, trim:-trim, trim:-trim]
    else:
        logging.debug(f'no mods requests. returning all channels.')
    return I


#  Rolony / cell coordinate helpers (shared by aggregate-* and bcseq stages).
#  apply_transform ports MATLAB transformPointsForward (bc_to_10x / lroi 40x->10x);
#  get_cellid / assign_rolony_to_cell port the segmentation-mask lookup used by
#  assign_gene_rolonies and assign_bc2cell. Factored here so the bcseq basecall
#  stages reuse the exact same logic as aggregate-cellids/aggregate-transform.
#
def apply_transform(tform, coord_x, coord_y):
    '''
    Transform local (40x) coordinates to global downsized (10x) coordinates per
    tile, matching MATLAB transformPointsForward(tform, [x y]). 
    tform is an skimage transform callable accepting an (N,2) array of (x,y) points.
    Returns (x, y) arrays; empty lists if there are no input coordinates.
    '''
    if len(coord_x):
        if not (isinstance(coord_x, list) or isinstance(coord_x, np.ndarray)):
            coord_x = coord_x.to_list()
            coord_y = coord_y.to_list()
        q = np.zeros([len(coord_x), 2])
        q[:, 0] = np.reshape(coord_x, (1, -1))
        q[:, 1] = np.reshape(coord_y, (1, -1))
        v = tform(q)
        x = v[:, 0]
        y = v[:, 1]
    else:
        x = []
        y = []
    return x, y


def get_cellid(mask, coord_x, coord_y):
    '''
    Global transformation function:
    1. For any detected rolony-assigns it to a cell
    2. Returns the cell ids for all rolonies in this tile

    Look up the cell label at each rolony position, matching MATLAB
    mmassignrol2cell (imcell(sub2ind(...))). coord_x indexes axis 0 (rows),
    coord_y axis 1 (cols), consistent with aggregate-cellids. 
    Coordinates are rounded to nearest integer. 
    Returns an ndarray of cell ids (0 = outside any cell).
    '''
    coord_xl = [int(np.round(x)) for x in coord_x]
    coord_yl = [int(np.round(x)) for x in coord_y]
    cell_id = mask[coord_xl, coord_yl]
    return cell_id

def assign_rolony_to_cell(mask, coord_x, coord_y):
    """
    Global transformation function:
    1. Calls get_cellid function if there are rolonies detected in this tile or else assigns 
    empty cell id to this tile
    """
    #logging.debug(f'handling coord_x = {coord_x}, coord_y={coord_y}')
    if len(coord_x):
        cell_id=get_cellid(mask, coord_x, coord_y)
    else:
        cell_id=[] # earlier this was [] and was causing error later
    return cell_id

def make_tilename_idx_map(tilename_list):
    tilename_idx_map = {}
    tilename_list = nsort(tilename_list)
    for i, tilename in enumerate( tilename_list ):
        tilename_idx_map[tilename] = i
    return tilename_idx_map

def make_pos_idx_map( tilename_list, image_regex, position_group):
    '''
    make map (dict) from tilename to position INDEX (starting at 0)
    e.g.
    MAX_Pos1_000_000 -> 0
    MAX_Pos2_000_000 -> 1

    Retain order. 
    Tolerate non-integer position identifiers. 
    '''
    tilename_list = nsort(tilename_list)
    pos_list = []
    pos_id_map = {}
    for tilename in tilename_list:
        m = re.search(image_regex, tilename)
        if m is not None:
            pos = m.group(position_group)
            pos_list.append(pos)
        else:
            logging.error(f'unable to parse {tilename} for position!')
    unique_pos = list(dict.fromkeys(pos_list))
    index_list = []
    for i, tilename in enumerate(tilename_list):
        p = pos_list[i]
        pos_id_map[tilename] = unique_pos.index(p)
    return pos_id_map

def make_pos_id_map( tilename_list, image_regex, position_group):
    '''
    make map (dict) from tilename to position slice ID.
    e.g.
    MAX_Pos1_000_000 -> 1
    MAX_Pos2_000_000 -> 2

    Retain order. 
    Tolerate non-integer position identifiers. 
    '''
    tilename_list = nsort(tilename_list)
    pos_list = []
    pos_id_map = {}
    for tilename in tilename_list:
        m = re.search(image_regex, tilename)
        if m is not None:
            pos = m.group(position_group)
            pos_list.append(pos)
        else:
            logging.error(f'unable to parse {tilename} for position!')
    pos_id_map = dict(zip(tilename_list, pos_list))    
    return pos_id_map


def make_dict_dataframe(data_dict, keep_columns = None  ):
    ''' 
    keep_columns = ['cellid', 'lroi_x','lroi_y', 'seq', 'seq_hd' ]  
    
    
    '''
    outdf = pd.DataFrame()
    for col in list(data_dict.keys()):
        try:
            cser = pd.Series(data_dict[col])
            outdf[col] = cser
        except ValueError:
            logging.debug(f'column {col} not convertable to Series.')
    if keep_columns is not None:
        logging.debug(f'only keeping specified columns: {keep_columns}')
        outdf = outdf[ keep_columns ]
    outdf.reset_index(inplace=True, drop=True)
    return outdf

def make_slice_dataframe(data_dict, keep_columns = None  ):
    ''' 
    Assumes data keyed by slice id.
    Sets value of slice_id accordingly in final dataframe. 

    {0: {   'lroi_x': array([ 457.,  518.,  520., ..., 3108., 3125., 3146.]),
            'lroi_y': array([1646. , 3068.5,  731. , ..., 2582. , 1422. ,  822. ]),
            'gene_id': array([0, 0, 0, ..., 2, 2, 2]),
            'signal': array([74., 60., 75., ..., 39., 39., 34.]),
            'local_cell_id': array([0, 0, 0, ..., 0, 0, 0]),
            'lroi10x_x': array([5736.73265426, 6447.98265426, 5279.23265426, ..., 1302.25000012,
                    722.25000012,  422.25000012]),

    '''
    outdf_list = []
    for slice_idx in list(data_dict.keys()):
        data = data_dict[slice_idx]
        outdf = pd.DataFrame()
        for col in list(data.keys()):
            try:
                cser = pd.Series(data[col])
                outdf[col] = cser
            except ValueError:
                logging.debug(f'column {col} not convertable to Series.')
        if keep_columns is not None:
            logging.debug(f'only keeping specified columns: {keep_columns}')
            outdf = outdf[ keep_columns ]
        outdf['slice_id'] = slice_idx + 1
        outdf_list.append(outdf)
    outdf = pd.concat( outdf_list, ignore_index=True)
    outdf.reset_index(inplace=True, drop=True)
    return outdf



def make_tiledict_dataframe(tile_dict, exclude=[]):
    '''
    take tile_dict (or multi-variate dict of dicts indexed by single key, 
    with multiple sub-keys )

    create flat dataframe from all 
    
    { 't1' : { 'col1' : <list1>, 
               'col2' : <list2>},      ====>
      't2' : { 'col1' : <list3>, 
               'col2' : <list4>}             
    }
        
         t   col1  col2  
    -------------------
    0    t1   l1a  l2a
    1    t1   l1b  l2b 
    2    t1   l1c  l2c 
    3    t2   l3a  l4a
    4    t2   l3b  l4b
    5    t2   l3c  l4c
  
    '''
    outdf_list = []
    for tilename in list(tile_dict.keys()):
        tdf = pd.DataFrame()
        tile_data = tile_dict[tilename]
        for col in list(tile_data.keys()):
            try:
                cser = pd.Series(tile_data[col])
                tdf[col] = cser
            except ValueError as ve:
                #logging.debug(f'column not usable as Series.')
                pass
        tdf['tile_name'] = tilename
        outdf_list.append(tdf)
    outdf = pd.concat( outdf_list, ignore_index=True)
    outdf.reset_index(inplace=True, drop=True)
    return outdf