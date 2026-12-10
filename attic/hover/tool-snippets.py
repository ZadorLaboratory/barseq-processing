


    tilename_list = nsort(list(tile_data.keys()))
    logging.debug(f'tilename_list = {tilename_list}')
    ids, seq, sig, score, seq_hd, sig_hd, score_hd, slice_id = [], [], [], [], [], [], [], []
    for i, tilename in enumerate(tilename_list):
        data = tile_data[tilename]
        logging.debug(f'tilename = {tilename} keys={data.keys()}')
        local = np.asarray(data['local_cell_id'], dtype=np.int64)
        data_len = len(local)
        if data_len == 0:
            continue
        ids.append(local + i * starting_fov_idx * dummy_cell_num)
        seq.append(data['seq'])
        sig.append(data['sig'])
        score.append(data['score'])
        seq_hd.append(data['seq_hd'])
        sig_hd.append(data['sig_hd'])
        score_hd.append(data['score_hd'])
        slice_ids = np.full( data_len, i + 1  )
        slice_id.append( slice_ids) 

    out = {
        'cell_id': _concat(ids),
        'seq': _concat(seq),
        'sig': _concat(sig),
        'score': _concat(score),
        'seq_hd': _concat(seq_hd),
        'sig_hd': _concat(sig_hd),
        'score_hd': _concat(score_hd),
        'slice_id': _concat(slice_id),
        'fov_names': tilename_list,
    }
    n = 0 if out['cell_id'] is None else len(out['cell_id'])
    
    dir, base, label, ext = split_path(outfile)
    of = os.path.join(outdir, f'{base}.joblib')
    logging.info(f'merged soma-bc: {n} cells across {len(tilename_list)} tiles. writing {of}')
    joblib.dump(out, outfile)

    # Translate bases.
    keep_columns = ['local_cell_id', 'seq', 'seq_hd', 'slice_id']  
    dir, base, label, ext = split_path(outfile)
    of = os.path.join(dir, f'{base}_df.tsv')   

    dflist = []
    for i, tilename in enumerate(tilename_list):
        df = pd.DataFrame()
        for data_col in list( tile_data[tilename].keys()):
            if data_col in keep_columns:
                df[data_col] = list( tile_data[tilename][data_col] )
                if data_col == 'local_cell_id' :
                    df['cell_id'] = df['local_cell_id'] + ( i * starting_fov_idx * dummy_cell_num )
                    logging.debug(f'handling cell_id assignment for {tilename}')
                if data_col == 'seq' or data_col == 'seq_hd':
                    seq_bases = []
                    for ar in tile_data[tilename][data_col]:
                        base_list = list(ar)
                        seq_bases.append( ''.join( [ basecall_channels[ y - 1 ] for y in base_list ] ))
                    df[f'{data_col}_sequence'] = seq_bases
                    df = df.drop([data_col], axis=1)
            else:
                logging.debug(f'ignoring non-keep data column {data_col}')
        df['tilename'] = tilename
        df['slice_id'] = i + 1        
        dflist.append(df)
    outdf = merge_dfs(dflist)
    outdf = fix_barseq_column_types(outdf)
    logging.info(f'writing basecall-soma-bcseq TSV: {of}')
    outdf.to_csv(outfile, sep='\t')        
    logging.info('Done.')

    #  translate sequences and create Pandas dataframe. 

    df = pd.DataFrame()
    df['local_cell_id'] = list(cellid_data)
    seq_bases = []
    for ar in seq_data:
        base_list = list(ar)
        seq_bases.append( ''.join( [ basecall_channels[ y - 1 ] for y in base_list ] )            )
    df['sequence'] = seq_bases

    # Allow uncalled bases to appear in sequence_hd
    basecall_channels.append('N')
    seq_hd_bases = []
    for ar in seq_hd_data:
        base_list = list(ar)
        seq_hd_bases.append( ''.join( [ basecall_channels[ y - 1 ] for y in base_list ] )            )
    df['sequence_hd'] = seq_hd_bases    